"""Export reproducible complete-board observations and their diagnostics."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
from synthetic_scenes.coordinates import transform_board
from synthetic_scenes.minesweeper.board import CellState
from synthetic_scenes.provenance import run_provenance
from synthetic_scenes.render import render_scene

from ..labels import encode_cell_targets
from .generation_report import GenerationReport
from .palette_sampler import PaletteSamplingError, sample_palette
from .sampler import BoardRequest, RejectedAttempt, plan_render, render_appearance, sample_request
from .sampling_config import SPLITS, TARGET_NUMBERS, SamplingConfig, preset
from .schema import (
    EVALUATION_POLICY, INCOMPLETE_MARKER, SCHEMA_VERSION, config_fingerprint, label_contract,
    validate_annotation, validate_manifest,
)


GENERATOR_REVISION = "cell-recognition-board-export-v2"
REPORT_NAME = "generation_report.json"


class GenerationExhaustedError(RuntimeError):
    """The configured retry budget could not fill one requested sample."""


def _manifest(destination, config):
    provenance = run_provenance(Path(__file__).resolve().parent, "cell-recognition")
    source_revision = provenance["source"]["commit"] or "unavailable"
    version = provenance["environment"]["dependencies"].get("synthetic-scenes") or "unavailable"
    return {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": destination.name,
        "evaluation_policy": EVALUATION_POLICY,
        "labels": label_contract(),
        "sampling_config": config.to_dict(),
        "config_sha256": config_fingerprint(config),
        "provenance": {
            "generator_revision": GENERATOR_REVISION,
            "renderer_revision": f"synthetic-scenes@{version}:{source_revision}",
            "source_revision": source_revision,
            "environment": {
                **provenance["environment"], "source": provenance["source"],
                "fonts": provenance["fonts"],
            },
        },
    }


def _render_board(request, plan, *, palette=None):
    target_number = TARGET_NUMBERS.get(request.target_category)
    specification = {
        "mode": "grid", "seed": request.scene_seed,
        "windows": [{
            "type": "minesweeper",
            "content": {
                "rows": request.rows, "columns": request.columns, "mine_count": request.mine_count,
                "status": request.status, "progress": request.requested_progress,
                "seed": request.game_seed, "elapsed_seconds": request.elapsed_seconds,
                "generation_mode": "targeted" if target_number is not None else "normal",
                "target_number": target_number, "question_mark_count": request.requested_question_marks,
                "appearance": render_appearance(request, plan, palette=palette),
            },
        }],
    }
    try:
        image, _, annotations = render_scene(specification, details=("cell",), wallpaper_assets={})
    except ValueError as exc:
        # The shared generator raises ValueError before raster allocation for
        # these failed requests. Propagate other errors as export failures.
        known_rejections = {
            "No feasible target position": "target_infeasible",
            "Not enough covered, unflagged cells": "question_marks_infeasible",
            "Could not generate an active game": "active_progress",
        }
        for message, reason in known_rejections.items():
            if str(exc).startswith(message):
                raise RejectedAttempt(reason, str(exc)) from exc
        raise
    board, = annotations["boards"]
    if image.mode != "RGB" or image.size != plan.native_size:
        raise RuntimeError(f"Unexpected renderer canvas {image.mode} {image.size}, expected RGB {plan.native_size}")
    if (board["boxes"]["grid"] != (0, 0, *image.size)
            or (board["x_edges"][0], board["x_edges"][-1]) != (0, image.width)
            or (board["y_edges"][0], board["y_edges"][-1]) != (0, image.height)):
        raise RuntimeError("Renderer lattice no longer exactly spans the native board canvas")
    params = board["style_parameters"]
    final_pitch = (params["pitch_x"] * (plan.final_size[0] / image.width),
                   params["pitch_y"] * (plan.final_size[1] / image.height))
    if final_pitch != plan.final_pitch:
        raise RuntimeError("Renderer repeat pitch disagrees with the measured plan")
    return image, board


def _annotation(request, board, plan, split, sample_id, fingerprint, *, palette=None):
    native_width, native_height = plan.native_size
    final_width, final_height = plan.final_size
    geometry = transform_board(board, sx=final_width / native_width, sy=final_height / native_height)
    # The verified native endpoints map exactly to the final raster extent.
    # Use that exact integer at the two endpoints to avoid floating-point error.
    x_edges = [0.0, *geometry["x_edges"][1:-1], float(final_width)]
    y_edges = [0.0, *geometry["y_edges"][1:-1], float(final_height)]
    states = board["cell_states"]
    opened = board["opened_surfaces"]
    encoded = encode_cell_targets(states, opened_surfaces=opened)
    revealed = int(np.count_nonzero(encoded.visible <= CellState.EIGHT))
    flags = int(np.count_nonzero(np.isin(encoded.visible, (CellState.FLAG, CellState.WRONG_FLAG))))
    visible_marks = int(np.count_nonzero(encoded.visible == CellState.QUESTION_MARK))
    position = board["target_position"]
    observed = None
    if request.target_category is not None:
        observed = position is not None and int(encoded.visible[tuple(position)]) == TARGET_NUMBERS[request.target_category]
        if not observed:
            raise RejectedAttempt("target_not_visible", "Generated board did not display the requested number")
    return {
        "schema_version": SCHEMA_VERSION, "split": split, "sample_id": sample_id,
        "config_sha256": fingerprint,
        "source": {
            "board_id": board["board_id"], "game_state_id": board["game_state_id"],
            "status": board["status"], "rows": board["rows"], "columns": board["columns"],
            "image_size": list(plan.final_size), "x_edges": x_edges, "y_edges": y_edges,
            "cell_states": states, "opened_surfaces": opened,
            "rendering": {
                "mode": "grid", "renderer": board["renderer"], "style": board["style"],
                "theme": board["theme"], "native_size": list(plan.native_size),
                "style_parameters": board["style_parameters"],
            },
        },
        "targets": {"surface": encoded.surface.tolist(), "content": encoded.content.tolist(),
                    "surface_valid": encoded.surface_valid.tolist()},
        "provenance": {
            "sample_seed": request.sample_seed, "game_seed": request.game_seed,
            "scene_seed": request.scene_seed, "appearance_seed": request.appearance_seed,
            "board_category": request.board_category, "pitch_bin": request.pitch_bin,
            "requested_pitch": request.requested_pitch, "appearance_policy": request.appearance_policy,
            "progress_category": request.progress_category, "requested_progress": request.requested_progress,
            "realized_progress": revealed / (request.rows * request.columns - request.mine_count),
            "mine_count": request.mine_count, "elapsed_seconds": request.elapsed_seconds,
            "flag_count": flags, "revealed_count": revealed,
            "generation_mode": board["generation_mode"], "target_category": request.target_category,
            "target_position": position, "target_observed": observed,
            "requested_question_marks": request.requested_question_marks,
            "visible_question_marks": visible_marks,
            **({"strong_palette": palette.provenance} if palette is not None else {}),
        },
    }


def scale_board_image(image, plan):
    """Apply the exporter's single native-to-source raster resize."""
    if image.size != plan.native_size:
        raise ValueError("source image does not match the native render plan")
    return image if image.size == plan.final_size else image.resize(plan.final_size, Image.Resampling.LANCZOS)


def _write_json(path, value):
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")
    pending.replace(path)


def _write_observation(directory, image, annotation):
    pending = directory.with_name(f".{directory.name}.pending")
    pending.mkdir()
    image.save(pending / "image.png", format="PNG", compress_level=1)
    _write_json(pending / "annotation.json", annotation)
    pending.rename(directory)


def generate_dataset(destination: str | Path, config: SamplingConfig | str = "smoke") -> dict:
    """Export into a fresh or empty directory and return the generation report.

    An export is complete only if dataset.json exists and _INCOMPLETE does
    not. Failure keeps the marker, partial samples, and a diagnostic report
    if writable. Use a new empty directory for another attempt.
    """
    if isinstance(config, str):
        config = preset(config)
    if not isinstance(config, SamplingConfig):
        raise TypeError("config must be a SamplingConfig or preset name")
    # Revalidate and detach nested settings, which are mutable on the input.
    config = SamplingConfig.from_dict(config.to_dict())
    root = Path(destination).resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise FileExistsError(f"Dataset destination is not empty: {root}")

    manifest = _manifest(root, config)
    validate_manifest(manifest)
    fingerprint = manifest["config_sha256"]
    report = GenerationReport(config)
    root.mkdir(parents=True, exist_ok=True)
    marker = root / INCOMPLETE_MARKER
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"config_sha256": fingerprint, "sampling_config": config.to_dict()}, stream)
        stream.write("\n")

    split = sample_id = attempt = request = None
    try:
        for split_name in SPLITS:
            (root / split_name).mkdir()
        for split in SPLITS:
            for index in range(getattr(config, split)):
                sample_id = f"{index:06d}"
                reasons = {}
                request = None
                for attempt in range(config.max_attempts_per_sample):
                    request = sample_request(config, split, index, attempt)
                    report.attempt(split, request)
                    try:
                        plan = plan_render(request, config)
                        palette = None
                        if request.appearance_policy == "strong":
                            try:
                                palette = sample_palette(request.style, request.appearance_seed,
                                                         request.palette_relationship, config.strong_palette)
                            except PaletteSamplingError as exc:
                                report.observe_palette_candidates(split, exc.candidates)
                                raise RejectedAttempt("palette_infeasible", str(exc)) from exc
                            report.observe_palette_candidates(split, palette.candidates)
                            image, board = _render_board(request, plan, palette=palette)
                        else:
                            image, board = _render_board(request, plan)
                        owner = report.board_splits.get(board["board_id"])
                        if owner is not None and owner != split:
                            raise RejectedAttempt("cross_split_board", f"Minefield already belongs to {owner}")
                        annotation = _annotation(request, board, plan, split, sample_id, fingerprint, palette=palette)
                    except RejectedAttempt as exc:
                        report.reject(split, request, exc.reason)
                        reasons[exc.reason] = reasons.get(exc.reason, 0) + 1
                        last_detail = str(exc)
                        continue
                    validate_annotation(annotation, manifest=manifest)
                    image = scale_board_image(image, plan)
                    _write_observation(root / split / sample_id, image, annotation)
                    report.accept(split, request, annotation)
                    break
                else:
                    raise GenerationExhaustedError(
                        f"{split}/{sample_id} exhausted {config.max_attempts_per_sample} attempts "
                        f"({reasons}); last rejection: {last_detail}. See {root / REPORT_NAME}."
                    )
            if report.splits[split]["exported_boards"] != getattr(config, split):
                raise RuntimeError(f"Exported board count does not match the requested {split} split")
        summary = report.summary("complete", fingerprint)
        _write_json(root / REPORT_NAME, summary)
        _write_json(root / "dataset.json", manifest)
        marker.unlink()
        return summary
    except (Exception, KeyboardInterrupt) as exc:
        failure = {
            "type": type(exc).__name__, "message": str(exc), "split": split,
            "sample_id": sample_id, "attempt": attempt,
            "last_request": asdict(request) if isinstance(request, BoardRequest) else None,
        }
        try:
            _write_json(root / REPORT_NAME, report.summary("failed", fingerprint, failure))
        except OSError as report_error:
            exc.add_note(f"Could not write {REPORT_NAME}: {report_error}")
        raise
