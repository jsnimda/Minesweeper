"""Evaluate boundary-first recognition on independent complete screenshots.

Only the perturbed physical box initializes recognition. Annotations are used
for scoring after recognition, not for tile placement or acceptance. This is
an oracle-box perturbation protocol, not a detector or negative-board test.
"""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from ..dataset.global_dataset import validate_global_dataset
from ..models.factory import checkpoint_spec, load_checkpoint_model
from ..models.unet import phase_predictions
from ..recognition.adaptive_search import SearchSettings
from ..recognition.boundary_recognition import recognize_boundary_adaptive
from ..recognition.boundary_snap import snap_boundary
from ..recognition.boundary_validation import BoundaryGeometrySettings
from ..recognition.observation_planning import known_rectangle
from ..recognition.occupancy_evidence import project_occupancy_batch
from ..recognition.boundary_projection import boundary_projections_to_cpu, project_boundary_batch
from ..recognition.phase_evidence import CompactPrediction, phase_projections_to_cpu, project_phase_batch
from ..training.device import select_device
from .runs import file_hash, read_completed, recognition_fingerprint


REPORT_VERSION = 1
PERTURBATION = 0.10
LATTICE_TOLERANCE = 0.10
LATTICE_ALIGNMENT = "nearest_predicted_edge_at_target_origin"
SIDES = ("left", "top", "right", "bottom")
INITIAL_PADDING = 0
DEFAULT_INFERENCE_BATCH_SIZE = 8


def perturb_detection_box(box, *, seed, sample_id):
    """One independent deterministic draw per sample and side; no clipping."""
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    values = np.asarray(box, dtype=float)
    if (values.shape != (4,) or not np.isfinite(values).all()
            or np.any(values[2:] <= values[:2])):
        raise ValueError("expected a finite positive-area xyxy box")
    rng = np.random.default_rng(np.random.SeedSequence([seed, int(sample_id)]))
    fractions = rng.uniform(-PERTURBATION, PERTURBATION, size=4)
    delta = fractions * np.tile(values[2:] - values[:2], 2)
    return tuple(float(v) for v in values + delta), tuple(float(v) for v in fractions)


def _lattice_record(lattice, target):
    if lattice is None:
        return None
    return _score_lattice({
        key: float(getattr(lattice, key))
        for key in ("pitch_x", "pitch_y", "origin_x", "origin_y")
    }, target)


def _score_lattice(parameters, target):
    result = {}
    normalized = []
    for axis in ("x", "y"):
        pitch = target[f"pitch_{axis}"]
        origin = target[f"origin_{axis}"]
        predicted_pitch = float(parameters[f"pitch_{axis}"])
        predicted_origin = float(parameters[f"origin_{axis}"])
        pitch_error = abs(predicted_pitch - pitch)
        # A periodic origin is only defined modulo its own lattice pitch.
        # Measure at the annotated first grid line, not at screenshot zero.
        snapped = snap_boundary(origin, origin=predicted_origin, pitch=predicted_pitch)
        alignment = abs(snapped.lattice_coordinate - origin)
        result.update({
            f"pitch_{axis}": predicted_pitch,
            f"origin_{axis}": predicted_origin,
            f"pitch_error_{axis}": pitch_error,
            f"alignment_error_{axis}": alignment,
            f"pitch_error_fraction_{axis}": pitch_error / pitch,
            f"alignment_error_cells_{axis}": alignment / pitch,
        })
        normalized.extend((pitch_error / pitch, alignment / pitch))
    result["correct"] = max(normalized) <= LATTICE_TOLERANCE
    return result


def _boundary_record(consensus, metadata):
    target = metadata["geometry"]
    rows, columns = metadata["board_dimensions"]
    sides = {}
    for side, axis, index, physical in zip(
        SIDES, ("x", "y", "x", "y"), (0, 0, columns, rows), target["visible_box"],
    ):
        pitch = target[f"pitch_{axis}"]
        origin = target[f"origin_{axis}"]
        vote = None if consensus is None else consensus.sides.get(side)
        position = None if vote is None else vote.physical_position
        coordinate = None if vote is None else vote.lattice_coordinate
        predicted_index = None if coordinate is None else snap_boundary(
            coordinate, origin=origin, pitch=pitch,
        ).lattice_index
        error = None if position is None else abs(float(position) - physical)
        sides[side] = {
            "target": physical,
            "position": position,
            "snapped_coordinate": coordinate,
            "expected_index": index,
            "predicted_index": predicted_index,
            "integer_error": None if predicted_index is None else abs(predicted_index - index),
            "exact": predicted_index == index,
            "error_px": error,
            "error_cells": None if error is None else error / pitch,
            "status": "unavailable" if vote is None else vote.status,
            "vote_count": 0 if vote is None else vote.vote_count,
            "mode_indices": [] if vote is None else list(vote.mode_indices),
            "disagreement": None if vote is None else vote.disagreement,
            "agreement_fraction": None if vote is None else vote.agreement_fraction,
            "failed_chains": 0 if vote is None else vote.failed_chains,
            "skipped_chains": 0 if vote is None else vote.skipped_chains,
            "duplicate_votes": 0 if vote is None else vote.duplicate_votes,
            "votes": [] if vote is None else [asdict(item) for item in vote.votes],
        }
    return sides


def _observation_record(observation):
    tile = observation.prepared
    known = known_rectangle(tile.known_mask)
    width, height = tile.image.size
    return {
        "source_box": list(tile.input_to_screen((0, 0, width, height))),
        "known_source_box": None if known is None else list(tile.input_to_screen(known)),
        "actual_scale": [tile.crop_transform.scale_x, tile.crop_transform.scale_y],
        "predicted": observation.predicted,
    }


def _geometry_correct(rows_correct, columns_correct, lattice, boundaries):
    return bool(rows_correct and columns_correct and lattice is not None
                and lattice["correct"] and all(side["exact"] for side in boundaries.values()))


def recognition_record(result, metadata):
    """Score resolved sides even if no complete candidate can be constructed."""
    validation = result.validation
    consensus = None if validation is None else validation.consensus
    occupancy = None if validation is None else validation.occupancy
    lattice = _lattice_record(result.final_lattice, metadata["geometry"])
    boundaries = _boundary_record(consensus, metadata)
    geometry = result.candidate_geometry
    rows, columns = metadata["board_dimensions"]
    candidate = None
    if geometry is not None:
        candidate = {
            "rows": geometry.rows,
            "columns": geometry.columns,
            "lattice_box": [float(v) for v in (
                geometry.x_edges[0], geometry.y_edges[0],
                geometry.x_edges[-1], geometry.y_edges[-1],
            )],
            "physical_box": list(result.physical_box),
        }
    rows_correct = geometry is not None and geometry.rows == rows
    columns_correct = geometry is not None and geometry.columns == columns
    correct = _geometry_correct(rows_correct, columns_correct, lattice, boundaries)
    search = result.boundary_search
    phase = None if result.lattice_evidence is None else result.lattice_evidence.global_phase
    return {
        **({"phase_lattice": {
            "method": phase.method,
            "reasons": list(phase.reasons),
            "signal_lengths": None if phase.signals is None else [len(axis.signal) for axis in phase.signals],
            "checks": [[None if check is None else asdict(check) for check in pair] for pair in phase.checks],
        }} if phase is not None else {}),
        "status": result.status,
        "accepted": result.accepted,
        "reasons": list(result.reasons),
        "candidate": candidate,
        "correct": correct,
        "rows_correct": rows_correct,
        "columns_correct": columns_correct,
        "lattice": lattice,
        "boundaries": boundaries,
        "vote_count": 0 if consensus is None else consensus.vote_count,
        "total_disagreement": None if consensus is None else consensus.total_disagreement,
        "mean_disagreement": None if consensus is None else consensus.mean_disagreement,
        "occupancy": None if occupancy is None else {
            **asdict(occupancy),
            "interior_confidence": occupancy.interior_confidence,
            "explained_fraction": occupancy.explained_fraction,
            "coverage": occupancy.coverage,
        },
        "search": {
            "termination": result.search.termination,
            "selected_scale": result.selected_scale,
            "selected_trial_index": result.search.selected_trial_index,
            "trials": [{
                "scale": trial.scale,
                "actual_scale": list(trial.actual_scale),
                "source_box": list(trial.source_box),
                "local_accepted": trial.local_accepted,
                "source_pitch": trial.source_pitch,
                "reasons": list(trial.reasons),
            } for trial in result.search.trials],
            "initial_tiles": 0 if search is None else len(search.initial_indices),
            "unique_observations": 0 if search is None else len(search.observations),
            "reused_observations": 0 if search is None else search.reused_observations,
            "retry_observations": 0 if search is None else (
                len(search.observations) - len(set(search.initial_indices)) - result.coverage_observation_count
            ),
            "coverage_observations": result.coverage_observation_count,
            "initial_indices": [] if search is None else list(search.initial_indices),
            "observations": [] if search is None else [_observation_record(observation) for observation in search.observations],
            "chains": [] if search is None else [{
                "initial_index": chain.initial_index,
                "side": chain.side,
                "status": chain.status,
                "source_position": chain.source_position,
                "attempts": [asdict(attempt) for attempt in chain.attempts],
            } for chain in search.chains],
        },
        "model_calls": {
            "total": result.total_model_calls,
            "preliminary": len(result.search.trials),
            "final": result.final_model_calls,
            "coverage": result.coverage_model_calls,
            "reused_predictions": result.reused_predictions,
        },
        "timing_ms": {
            "search": result.search_ms,
            "final_preparation": result.final_preparation_ms,
            "final_observation": result.final_observation_ms,
            "global": result.global_ms,
            "coverage": result.coverage_ms,
        },
    }


def _rate(numerator, denominator):
    return numerator / denominator if denominator else None


def _distribution(values):
    values = [float(v) for v in values if v is not None]
    return {
        "count": len(values),
        "mean": _rate(sum(values), len(values)),
        "p50": float(np.percentile(values, 50)) if values else None,
        "p95": float(np.percentile(values, 95)) if values else None,
        "total": sum(values) if values else None,
    }


def _summarize_boundaries(sides):
    snapped = [side for side in sides if side["integer_error"] is not None]
    recovered = [side for side in sides if side["position"] is not None]
    exact = sum(side["exact"] for side in sides)
    return {
        "eligible": len(sides),
        "recovered": len(recovered),
        "missing": len(sides) - len(recovered),
        "snapped": len(snapped),
        "exact": exact,
        "exact_accuracy": _rate(exact, len(sides)),
        "integer_error": _distribution(side["integer_error"] for side in snapped),
        "physical_error_px": _distribution(side["error_px"] for side in recovered),
        "physical_error_cells": _distribution(side["error_cells"] for side in recovered),
    }


def _summarize_group(records):
    count = len(records)
    candidates = [r for r in records if r["candidate"] is not None]
    accepted = [r for r in records if r["accepted"]]
    correct = sum(r["correct"] for r in records)
    correct_accepted = sum(r["correct"] for r in accepted)
    lattices = [r["lattice"] for r in records if r["lattice"] is not None]
    occupancies = [r["occupancy"] for r in records if r["occupancy"] is not None]
    return {
        "samples": count,
        "candidates": len(candidates),
        "missing_candidates": count - len(candidates),
        "correct_candidates": correct,
        "candidate_accuracy": _rate(correct, count),
        "candidate_conditional_accuracy": _rate(correct, len(candidates)),
        "rows_accuracy": _rate(sum(r["rows_correct"] for r in records), count),
        "columns_accuracy": _rate(sum(r["columns_correct"] for r in records), count),
        "accepted": len(accepted),
        "acceptance_rate": _rate(len(accepted), count),
        "correct_accepted": correct_accepted,
        "accepted_accuracy": _rate(correct_accepted, len(accepted)),
        "correct_accepted_rate": _rate(correct_accepted, count),
        "incorrect_accepted": len(accepted) - correct_accepted,
        "correct_rejected": correct - correct_accepted,
        "incorrect_or_missing_rejected": count - len(accepted) - (correct - correct_accepted),
        "statuses": dict(Counter(r["status"] for r in records)),
        **({"phase_lattice_methods": dict(Counter(
            r["phase_lattice"]["method"] for r in records if "phase_lattice" in r
        ))} if any("phase_lattice" in r for r in records) else {}),
        **({"prediction_payload_bytes": _distribution(r.get("prediction_payload_bytes") for r in records)}
           if any("prediction_payload_bytes" in r for r in records) else {}),
        "reasons": dict(Counter(reason for r in records for reason in r["reasons"])),
        "lattice": {
            "available": len(lattices),
            "correct": sum(v["correct"] for v in lattices),
            "accuracy": _rate(sum(v["correct"] for v in lattices), count),
            **{key: _distribution(v[key] for v in lattices) for axis in ("x", "y") for key in (
                f"pitch_error_{axis}", f"alignment_error_{axis}",
                f"pitch_error_fraction_{axis}", f"alignment_error_cells_{axis}",
            )},
        },
        "boundaries": {
            "all": _summarize_boundaries([r["boundaries"][side] for r in records for side in SIDES]),
            "by_direction": {side: _summarize_boundaries([r["boundaries"][side] for r in records]) for side in SIDES},
            "total_disagreement": _distribution(r["total_disagreement"] for r in records),
            "mean_disagreement": _distribution(r["mean_disagreement"] for r in records),
        },
        "occupancy": {key: _distribution(v[key] for v in occupancies) for key in (
            "interior_confidence", "explained_fraction", "coverage",
        )},
        "search": {
            "selected_scales": dict(Counter(str(r["search"]["selected_scale"]) for r in records)),
            "chain_statuses": dict(Counter(c["status"] for r in records for c in r["search"]["chains"])),
            **{key: _distribution(r["search"][key] for r in records) for key in (
                "initial_tiles", "unique_observations", "retry_observations", "coverage_observations", "reused_observations",
            )},
        },
        "model_calls": {key: _distribution(r["model_calls"].get(key) for r in records) for key in (
            "total", "preliminary", "final", "coverage", "reused_predictions",
            *(("forward_passes",) if any("forward_passes" in r["model_calls"] for r in records) else ()),
        )},
        "timing_ms": {key: _distribution(r["timing_ms"][key] for r in records) for key in (
            "image_loading", "recognition", "inference", "search", "final_preparation", "final_observation", "global", "coverage",
        )},
        **({"decoding_timings_ms": {
            key: _distribution(r.get("decoding_timings_ms", {}).get(key) for r in records)
            for key in sorted({key for r in records for key in r.get("decoding_timings_ms", {})})
        }} if any("decoding_timings_ms" in r for r in records) else {}),
    }


def rescore_global_records(records):
    """Recompute lattice and reconstruction correctness from saved records.

    Does not run recognition, change acceptance decisions, or modify the
    original records or report. Use summarize_global on the returned records
    to compare the corrected scores with historical scores in memory.
    """
    rescored = []
    for record in records:
        lattice = None if record["lattice"] is None else _score_lattice(
            record["lattice"], record["target_geometry"],
        )
        rescored.append({
            **record,
            "lattice": lattice,
            "correct": _geometry_correct(
                record["rows_correct"], record["columns_correct"], lattice, record["boundaries"],
            ),
        })
    return rescored


def summarize_global(records):
    return {
        "all": _summarize_group(records),
        "by_category": {category: _summarize_group([r for r in records if r["category"] == category])
                        for category in sorted({r["category"] for r in records})},
    }


class ModelPredictor:
    """Same RGB normalization and activation as the observation evaluator."""

    def __init__(self, model, device, batch_size=DEFAULT_INFERENCE_BATCH_SIZE):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("inference batch size must be a positive integer")
        self.model = model
        self.device = device
        self.batch_size = batch_size
        self.inference_ms = 0.0
        self.calls = 0  # Number of input images, not forward passes.
        self.forward_passes = 0
        self.prediction_payload_bytes = 0  # Host output size, not measured bus traffic.

    def __call__(self, canvas):
        return self.predict_batch((canvas,))[0]

    def predict_batch(self, canvases):
        """Bound memory by batch size; return fields in input order."""
        return self._predict_batches(canvases)

    def predict_batch_compact(self, canvases, known_masks):
        """Transfer only compact phase/boundary vectors and movement means.

        Existing dense callers still receive all nine fields from predict_batch.
        The compact path does not retain any dense prediction maps.
        """
        return self._predict_batches(canvases, known_masks=known_masks)

    def predict_with_phase(self, canvas, known_mask):
        """Project preliminary phase on device but keep dense fields for reuse."""
        return self._predict_batches((canvas,), known_masks=(known_mask,), retain_dense=True)[0]

    def _predict_batches(self, canvases, *, known_masks=None, retain_dense=False):
        if known_masks is not None:
            if len(known_masks) != len(canvases):
                raise ValueError("expected one known mask per canvas")
            for canvas, mask in zip(canvases, known_masks):
                if np.shape(mask) != np.shape(canvas)[:2] or np.asarray(mask).dtype != np.bool_:
                    raise ValueError("expected a boolean known mask matching each canvas")
        outputs = []
        for first in range(0, len(canvases), self.batch_size):
            start = perf_counter()
            images = np.stack(canvases[first:first + self.batch_size])
            tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
            tensor = tensor.to(self.device, dtype=torch.float32).div_(255)
            with torch.inference_mode():
                logits = self.model(tensor)
                if not torch.isfinite(logits).all():
                    raise FloatingPointError("nonfinite global model prediction")
                fields = phase_predictions(logits)
                if known_masks is None:
                    outputs.extend(fields.cpu().numpy())
                    self.prediction_payload_bytes += fields.numel() * fields.element_size()
                else:
                    masks = torch.from_numpy(np.stack(known_masks[first:first + len(images)])).to(self.device)
                    x, y = project_phase_batch(fields, masks)
                    phase = phase_projections_to_cpu(x, y)
                    self.prediction_payload_bytes += x.numel() * x.element_size() + y.numel() * y.element_size()
                    if retain_dense:
                        outputs.extend(zip(fields.cpu().numpy(), phase))
                        self.prediction_payload_bytes += fields.numel() * fields.element_size()
                    else:
                        bx, by = project_boundary_batch(fields, masks)
                        boundaries = boundary_projections_to_cpu(bx, by)
                        self.prediction_payload_bytes += bx.numel() * bx.element_size() + by.numel() * by.element_size()
                        statistics = project_occupancy_batch(fields, masks).cpu().numpy()
                        self.prediction_payload_bytes += statistics.nbytes
                        outputs.extend(
                            CompactPrediction(
                                phase=projection,
                                occupancy=None,
                                boundaries=sides,
                                occupancy_statistics=means,
                            )
                            for projection, sides, means in zip(phase, boundaries, statistics)
                        )
            self.inference_ms += (perf_counter() - start) * 1000
            self.calls += len(images)
            self.forward_passes += 1
        return outputs


def evaluate_screenshots(root, entries, predict, *, seed=42, search_settings=SearchSettings(),
                         acceptance_settings=BoundaryGeometrySettings(), progress=True):
    """Evaluate all manifest entries once; predictor and settings are annotation-free."""
    records = []
    if progress:
        from tqdm.auto import tqdm
        entries = tqdm(entries, desc="global geometry", unit="screenshot")
    for entry in entries:
        box, fractions = perturb_detection_box(entry["geometry"]["visible_box"], seed=seed, sample_id=entry["sample_id"])
        start = perf_counter()
        with Image.open(Path(root) / entry["image"]) as source:
            image = source.convert("RGB")
        loading_ms = (perf_counter() - start) * 1000
        inference_before = predict.inference_ms
        calls_before = predict.calls
        passes_before = getattr(predict, "forward_passes", None)
        bytes_before = getattr(predict, "prediction_payload_bytes", None)
        start = perf_counter()
        result = recognize_boundary_adaptive(
            image, box, INITIAL_PADDING, predict,
            search_settings=search_settings,
            acceptance_settings=acceptance_settings,
        )
        recognition_ms = (perf_counter() - start) * 1000
        if predict.calls - calls_before != result.total_model_calls:
            raise RuntimeError("global recognition model call accounting mismatch")
        record = recognition_record(result, entry)
        if result.status == "search_unresolved":
            record["phase_lattice"] = {"method": "not_attempted", "reasons": list(result.reasons)}
        if bytes_before is not None:
            record["prediction_payload_bytes"] = predict.prediction_payload_bytes - bytes_before
        if passes_before is not None:
            record["model_calls"]["forward_passes"] = predict.forward_passes - passes_before
        if result.decoding_timings_ms is not None:
            record["decoding_timings_ms"] = result.decoding_timings_ms
        record.update({
            "sample_id": entry["sample_id"],
            "image": entry["image"],
            "category": entry["category"],
            "scene_mode": entry["scene_mode"],
            "image_size": entry["image_size"],
            "target_geometry": entry["geometry"],
            "target_dimensions": entry["board_dimensions"],
            "detection_box": list(box),
            "perturbation_fractions": list(fractions),
        })
        record["timing_ms"].update({
            "image_loading": loading_ms,
            "recognition": recognition_ms,
            "inference": predict.inference_ms - inference_before,
        })
        records.append(record)
        # Do not retain dense predictions from the previous screenshot.
        del result
    return records


def _dataset_snapshot(dataset_root):
    summary = validate_global_dataset(dataset_root)
    root = dataset_root / "global"
    entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["samples"]
    paths = ["manifest.json", "generation.json", *(entry["image"] for entry in entries)]
    identity = {name: file_hash(root / name) for name in paths}
    return entries, summary, identity


def _json_value(value):
    """Keep reports small and strict JSON, without dense observation arrays."""
    if isinstance(value, np.generic):
        return _json_value(value.item())
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_value(item) for item in value]
    return value


def _validate_report(report, settings, entries, summary):
    if (report["report_version"] != REPORT_VERSION or report["settings"] != settings
            or report["dataset"] != summary):
        raise ValueError("global report identity differs")
    records = report["records"]
    if not isinstance(records, list) or len(records) != len(entries):
        raise ValueError("global report count differs")
    for record, entry in zip(records, entries):
        box, fractions = perturb_detection_box(
            entry["geometry"]["visible_box"], seed=settings["seed"], sample_id=entry["sample_id"],
        )
        if (any(record[key] != entry[key] for key in ("sample_id", "category", "scene_mode", "image", "image_size"))
                or record["target_geometry"] != entry["geometry"]
                or record["target_dimensions"] != entry["board_dimensions"]
                or record["detection_box"] != list(box) or record["perturbation_fractions"] != list(fractions)
                or set(record["boundaries"]) != set(SIDES)
                or (record["accepted"] and record["candidate"] is None)):
            raise ValueError("global report sample differs")
    if report["summary"] != summarize_global(records):
        raise ValueError("global report summary differs")
    return report


def _load_report(destination, settings, entries, summary):
    try:
        report = read_completed(destination, settings, ("report_version", "settings", "dataset", "records", "summary"))
        return _validate_report(report, settings, entries, summary)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"Incomplete or incompatible global evaluation at {destination}; preserve it and choose a different evaluation name") from error


def evaluate_global_run(run, *, device, evaluation_root=None, seed=42, fresh=False,
                        search_settings=SearchSettings(), acceptance_settings=BoundaryGeometrySettings(),
                        progress=True, batch_size=DEFAULT_INFERENCE_BATCH_SIZE):
    """Evaluate or reuse the global child of an evaluation root.

    Independent of val/test reports. Reserve the global directory before
    inference, and write its completion metadata last. Never overwrite.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if not isinstance(search_settings, SearchSettings) or not isinstance(acceptance_settings, BoundaryGeometrySettings):
        raise ValueError("invalid recognition settings")
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("inference batch size must be a positive integer")
    root = Path(run.dataset_root).resolve()
    checkpoint = Path(run.checkpoint_path).resolve()
    evaluation_root = Path(evaluation_root) if evaluation_root is not None else run.directory / "evaluation"
    destination = evaluation_root / "global"
    if fresh and (destination.exists() or destination.is_symlink()):
        raise FileExistsError(destination)
    started = perf_counter()
    entries, summary, identity = _dataset_snapshot(root)
    target_device = select_device(device)
    architecture, parameters = checkpoint_spec(run.selected_state)
    settings = _json_value({
        "schema": REPORT_VERSION,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_hash(checkpoint),
        "architecture": architecture,
        "architecture_parameters": parameters,
        "training_dataset_identity": run.training_dataset_identity,
        "dataset_root": str(root),
        "global_identity": identity,
        "seed": seed,
        "perturbation": PERTURBATION,
        "lattice_tolerance": LATTICE_TOLERANCE,
        "lattice_alignment": LATTICE_ALIGNMENT,
        "initial_padding": INITIAL_PADDING,
        "search_settings": asdict(search_settings),
        "acceptance_policy": "lattice_and_boundary",
        "acceptance_settings": asdict(acceptance_settings),
        "recognition_sha256": recognition_fingerprint(),
        "model_source_sha256": {path.name: file_hash(path) for path in sorted(
            (Path(__file__).parents[1] / "models").glob("*.py"),
        )},
        "evaluator_sha256": file_hash(Path(__file__)),
        "device": str(target_device),
        "inference_batch_size": batch_size,
    })
    if destination.exists() or destination.is_symlink():
        return _load_report(destination, settings, entries, summary)
    destination.mkdir(parents=True, exist_ok=False)
    print(f"Global evaluation destination: {destination}")
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if (checkpoint_spec(state) != (architecture, parameters)
            or state.get("dataset_identity") != run.training_dataset_identity):
        raise ValueError("checkpoint differs from selected run")
    model = load_checkpoint_model(state).to(target_device).eval()
    predictor = ModelPredictor(model, target_device, batch_size=batch_size)
    records = _json_value(evaluate_screenshots(
        root / "global", entries, predictor, seed=seed,
        search_settings=search_settings, acceptance_settings=acceptance_settings, progress=progress,
    ))
    report = {
        "report_version": REPORT_VERSION,
        "settings": settings,
        "dataset": summary,
        "records": records,
        "summary": summarize_global(records),
        "elapsed_seconds": perf_counter() - started,
        "timing_semantics": (
            "Recognition wall time includes inference, preparation and decoding; inference is a nested interval "
            "including tensor preparation, transfer, forward pass, device activation, compact evidence projection and CPU transfer. "
            "Model calls count input images; forward_passes counts actual batches. Decoding subtimings "
            "are nested within the global stage (phase alignment, FFT, coherence and fallback within lattice). "
            "Prediction payload bytes count host output arrays, not measured bus traffic. Stage timings "
            "are host intervals. Elapsed includes dataset validation, hashing, model loading and aggregation, "
            "but excludes final identity verification and report writes. No warmup is excluded."
        ),
    }
    # Verify input identities again before marking a report complete.
    if _dataset_snapshot(root)[2] != identity or file_hash(checkpoint) != settings["checkpoint_sha256"]:
        raise ValueError("global evaluation inputs changed during inference")
    _validate_report(report, settings, entries, summary)
    path = destination / "report.json"
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    metadata = {"settings": settings, "report_sha256": file_hash(path)}
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return report


def load_saved_global_evaluation(evaluation_root):
    """Inspect the saved protocol, without device selection or model loading.

    Require the original dataset and checkpoint identities. Do not require
    today's recognition/evaluator fingerprint to equal the historical one.
    """
    destination = Path(evaluation_root) / "global"
    try:
        settings = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))["settings"]
        if (settings["schema"] != REPORT_VERSION or settings["perturbation"] != PERTURBATION
                or settings["lattice_tolerance"] != LATTICE_TOLERANCE or settings["initial_padding"] != INITIAL_PADDING
                or settings.get("lattice_alignment", LATTICE_ALIGNMENT) != LATTICE_ALIGNMENT):
            raise ValueError("unsupported global evaluation protocol")
        entries, summary, identity = _dataset_snapshot(Path(settings["dataset_root"]))
        if identity != settings["global_identity"] or file_hash(settings["checkpoint"]) != settings["checkpoint_sha256"]:
            raise ValueError("global evaluation input identity changed")
        return _load_report(destination, settings, entries, summary)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        raise ValueError(f"Incomplete or incompatible global evaluation at {destination}; preserve it and choose a different evaluation name") from error
