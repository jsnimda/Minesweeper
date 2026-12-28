"""Generate complete, native-resolution screenshots for geometry evaluation only.

The observation dataset must already exist. Only its new global/ subdirectory
is written; train/val/test and their identity metadata remain untouched.
"""
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import tempfile

from PIL import Image

from .targets import PhaseGeometry
from .identity import read_excluded_ids
from .validation import validate_saved_dataset


CATEGORY_WEIGHTS = {
    "small_complete": 20,
    "medium_complete": 30,
    "large_complete": 50,
}
GLOBAL_DATASET_VERSION = 1


def global_category_counts(count):
    """Allocate exact counts by largest remainder (ties in category order)."""
    if type(count) is not int or count < 1:
        raise ValueError("global screenshot count must be a positive integer")
    total = sum(CATEGORY_WEIGHTS.values())
    counts = {name: count * weight // total for name, weight in CATEGORY_WEIGHTS.items()}
    order = sorted(CATEGORY_WEIGHTS, key=lambda name: -(count * CATEGORY_WEIGHTS[name] % total))
    for name in order[:count - sum(counts.values())]:
        counts[name] += 1
    return counts


def _category_matches(category, rows, columns):
    longest = max(rows, columns)
    shortest = min(rows, columns)
    if category == "small_complete":
        return 5 <= shortest and longest <= 14
    if category == "medium_complete":
        return 8 <= shortest and 15 <= longest <= 39
    if category == "large_complete":
        return 40 <= rows <= 80 and 40 <= columns <= 100
    return False


def _dimensions(rng, category, game):
    rows, columns = game["rows"], game["columns"]
    if _category_matches(category, rows, columns):
        return rows, columns
    if category == "small_complete":
        return rng.randint(5, 14), rng.randint(5, 14)
    if category == "medium_complete":
        longer = rng.randint(15, 39)
        shorter = rng.randint(8, longer)
        return (longer, shorter) if rng.random() < 0.5 else (shorter, longer)
    if category == "large_complete":
        return rng.randint(40, 80), rng.randint(40, 100)
    raise ValueError(f"unknown screenshot category: {category}")


def _render_complete(rng, category, mode, config):
    """Reuse the shared appearance, desktop, capture, fitting and rendering paths."""
    from synthetic_scenes.augmentation import augment_scene
    from synthetic_scenes.preparation import prepare_scene, render_prepared
    from synthetic_scenes.sampling.scene import sample_scene
    from synthetic_scenes.sampling.legibility import apply_scene_legibility
    from synthetic_scenes.source_rejection import SourceRejected
    from .positive_preprocessing import rendered_geometry
    from .source import effective_source_policy

    policy = effective_source_policy(config.sampling, "positive")
    sampled = sample_scene(rng, mode=mode, policy=policy, split="test")
    scene = sampled["scene"]
    game = next(window["content"] for window in scene["windows"] if window["type"] == "minesweeper")
    rows, columns = _dimensions(rng, category, game)
    if (rows, columns) != (game["rows"], game["columns"]):
        density = game["mine_count"] / (game["rows"] * game["columns"])
        game.update(
            rows=rows,
            columns=columns,
            mine_count=max(1, min(rows * columns - 1, round(rows * columns * density))),
        )
    requested = deepcopy(scene)
    prepared = prepare_scene(
        scene,
        capture_parameters=sampled["capture"], sampling_metadata=sampled["metadata"], board_policy=policy.board,
        minimum_cell_size=policy.board.min_effective_cell_size,
        minimum_fit_size=policy.board.min_native_cell_size,
        native_budget=config.sampling.standalone_image_budget,
    )
    apply_scene_legibility(scene, sampled["metadata"], (1., 1.))
    image, resolved, annotations = render_prepared(prepared, details=("scene",))
    image, annotations = augment_scene(image, annotations, **sampled["capture"])
    if tuple(annotations["size"]) != image.size or len(annotations["boards"]) != 1:
        raise ValueError("expected one board and matching image dimensions")
    board = annotations["boards"][0]
    # Geometry sampling disables capture resizing, so the rendered style
    # parameters and image-space coordinates have the same pixel scale.
    if tuple(annotations["augmentations"][-1]["actual_scale"]) != (1.0, 1.0):
        raise ValueError("global screenshots must preserve native resolution")
    geometry = rendered_geometry(board)
    left, top, right, bottom = geometry.visible_box
    if not (0 < left < right < image.width and 0 < top < bottom < image.height):
        raise SourceRejected("physical board lacks exterior screenshot context", reason="source_extent")
    entry = {
        "category": category,
        "complete": True,
        "geometry": asdict(geometry),
        "board_dimensions": [board["rows"], board["columns"]],
        "board_id": board["board_id"],
        "image_size": list(image.size),
        "gap": board["style_parameters"]["gap"],
        "scene_mode": mode,
    }
    provenance = {
        "requested_scene": requested,
        "resolved_scene": resolved,
        "sampling": sampled["metadata"],
        "capture": annotations["augmentations"][-1],
        "starting_marker_positions": board.get("starting_marker_positions", []),
        "board": {key: board[key] for key in (
            "board_id", "game_state_id", "requested_cell_size", "resolved_cell_size", "style_parameters",
        )},
    }
    return image, entry, provenance


def _check_entry(entry):
    """Check source-space geometry, including agreement with physical grid bounds."""
    category = entry["category"]
    rows, columns = entry["board_dimensions"]
    width, height = entry["image_size"]
    if any(type(v) is not int or v < 1 for v in (rows, columns, width, height)):
        raise ValueError("invalid screenshot or board dimensions")
    if entry["complete"] is not True or not _category_matches(category, rows, columns):
        raise ValueError("invalid complete-board category")
    if entry["scene_mode"] not in ("desktop", "game"):
        raise ValueError("invalid global scene mode")
    if not isinstance(entry["board_id"], str) or not entry["board_id"]:
        raise ValueError("missing board identity")
    geometry = PhaseGeometry(**entry["geometry"])
    left, top, right, bottom = geometry.visible_box
    if not (0 < left < right < width and 0 < top < bottom < height):
        raise ValueError("physical board lacks exterior screenshot context")
    gap = entry["gap"]
    if not math.isfinite(gap) or not 0 <= gap < min(geometry.pitch_x, geometry.pitch_y):
        raise ValueError("invalid physical cell gap")
    pairs = (
        (left, geometry.origin_x + gap / 2),
        (top, geometry.origin_y + gap / 2),
        (right, geometry.origin_x + columns * geometry.pitch_x - gap / 2),
        (bottom, geometry.origin_y + rows * geometry.pitch_y - gap / 2),
    )
    if any(not math.isclose(a, b, rel_tol=1e-7, abs_tol=1e-5) for a, b in pairs):
        raise ValueError("physical box disagrees with lattice and board dimensions")


def _observation_identity(destination):
    metadata = validate_saved_dataset(destination)
    path = destination / "manifest.jsonl"
    return {
        "config_sha256": metadata["config_sha256"],
        "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def _generate_one(task, *, config, render, start_attempt=0, retries=None, extra_excluded=()):
    """Render and export one candidate using only its own deterministic seeds."""
    from synthetic_scenes.generation import excluded_boards, sample_attempt_seed
    from synthetic_scenes.png_encoding import export_png
    from synthetic_scenes.source_rejection import SourceRejected

    index, category = task["index"], task["category"]
    sample_id = f"{index:06d}"
    selection = random.Random(sample_attempt_seed(config.seed, "global", index, 0, "selection"))
    desktop_probability = {"small_complete": 0.8, "medium_complete": 0.5, "large_complete": 0.2}[category]
    mode = "desktop" if selection.random() < desktop_probability else "game"
    excluded = excluded_boards(task["excluded_path"])
    retries = Counter(retries)
    last_error = None
    for attempt in range(start_attempt, config.max_attempts):
        seed = sample_attempt_seed(config.seed, "global", index, attempt, "scene")
        try:
            image, entry, details = render(random.Random(seed), category, mode, config)
            _check_entry(entry)
            if entry["board_id"] in excluded or entry["board_id"] in extra_excluded:
                raise SourceRejected("duplicate board identity", reason="identity_overlap")
        except SourceRejected as exc:
            last_error = exc
            retries[exc.reason] += 1
            continue
        break
    else:
        raise RuntimeError(f"could not generate global/{sample_id} after {config.max_attempts} attempts") from last_error
    entry.update(
        sample_id=sample_id,
        image=f"images/{sample_id}.png",
    )
    export_png(image, Path(task["root"]) / entry["image"], encoder="pillow", compression=config.png_compression)
    return entry, {
        "sample_id": sample_id,
        "attempt_seed": seed,
        "attempt": attempt,
        "retries": dict(retries),
        **details,
    }


def generate_global_dataset(destination, count, config=None):
    """Append independent screenshots using the shared bounded worker pool.

    Workers exclude observation identities. The caller accepts results in sample
    order and resumes any same-global identity collision at the next attempt,
    preserving the sequential seed stream and retry budget for each sample.
    Observation counts are not used.
    """
    from synthetic_scenes.generation import export_directory, publish_exclusion_snapshot, worker_pool, write_json
    from synthetic_scenes.provenance import run_provenance
    from .sampling_config import GenerationConfig

    destination = Path(destination)
    root = destination / "global"
    if root.exists() or root.is_symlink():
        raise FileExistsError(f"Global dataset destination already exists: {root}")
    counts = global_category_counts(count)
    identity = _observation_identity(destination)
    excluded = read_excluded_ids((destination / "manifest.jsonl",))
    config = GenerationConfig() if config is None else GenerationConfig.from_dict(config.to_dict())
    categories = [name for name, amount in counts.items() for _ in range(amount)]
    entries, provenance = [], []
    seen = set(excluded)
    workers = min(config.workers, count)
    # Worker results carry metadata only; each worker writes its own PNG.
    with export_directory(root, record_manifest_failure=False) as output:
        (output / "images").mkdir()
        with tempfile.TemporaryDirectory(prefix="global-identities-") as temporary:
            exclusion = publish_exclusion_snapshot(temporary, "global", excluded)
            tasks = [{
                "split": "global",
                "index": index,
                "category": category,
                "excluded_path": str(exclusion),
                "root": str(output),
            } for index, category in enumerate(categories)]
            with worker_pool(workers, _generate_one, config=config, render=_render_complete) as collect:
                with collect(tasks, split="global", count=count, unit="screenshot", progress=config.progress) as results:
                    for task, (entry, details) in zip(tasks, results, strict=True):
                        if entry["board_id"] in seen:
                            retries = Counter(details["retries"])
                            retries["identity_overlap"] += 1
                            # Only this sample's file is replaced, after its worker
                            # has finished. Other samples have distinct paths.
                            entry, details = _generate_one(
                                task,
                                config=config,
                                render=_render_complete,
                                start_attempt=details["attempt"] + 1,
                                retries=retries,
                                extra_excluded=seen,
                            )
                        seen.add(entry["board_id"])
                        entries.append(entry)
                        provenance.append(details)
        if _observation_identity(destination) != identity:
            raise ValueError("observation dataset identity changed during global generation")
        write_json(output / "generation.json", {
            "version": GLOBAL_DATASET_VERSION,
            "count": count,
            "category_counts": counts,
            "seed": config.seed,
            "workers": workers,
            "font_split": "test",
            "png_compression": config.png_compression,
            "max_attempts": config.max_attempts,
            "sampling": config.sampling.to_dict(),
            "observation_identity": identity,
            "provenance": run_provenance(Path(__file__).resolve().parent, "grid-geometry"),
            "samples": provenance,
        })
        write_json(output / "manifest.json", {"samples": entries})
        _validate_global_dataset(destination, allow_incomplete=True)
    return root / "manifest.json"


def validate_global_dataset(destination):
    """Validate saved full screenshots without importing scene rendering dependencies."""
    return _validate_global_dataset(Path(destination))


def _validate_global_dataset(destination, *, allow_incomplete=False):
    root = destination / "global"
    if (root / "_INCOMPLETE").exists() and not allow_incomplete:
        raise ValueError("global dataset generation is incomplete")
    metadata = json.loads((root / "generation.json").read_text(encoding="utf-8"))
    entries = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["samples"]
    if metadata["version"] != GLOBAL_DATASET_VERSION or metadata["font_split"] != "test":
        raise ValueError("unsupported global dataset metadata")
    counts = global_category_counts(metadata["count"])
    if metadata["category_counts"] != counts or len(entries) != metadata["count"]:
        raise ValueError("incorrect global dataset counts")
    if metadata["observation_identity"] != _observation_identity(destination):
        raise ValueError("global dataset belongs to a different observation dataset")
    seen = read_excluded_ids((destination / "manifest.jsonl",))
    expected_images = set()
    actual_counts = Counter()
    for index, entry in enumerate(entries):
        sample_id = f"{index:06d}"
        relative = f"images/{sample_id}.png"
        if entry["sample_id"] != sample_id or entry["image"] != relative:
            raise ValueError("invalid global sample identity or image path")
        _check_entry(entry)
        if entry["board_id"] in seen:
            raise ValueError("duplicate or excluded global board identity")
        seen.add(entry["board_id"])
        expected_images.add(f"{sample_id}.png")
        actual_counts[entry["category"]] += 1
        with Image.open(root / relative) as image:
            if image.format != "PNG" or image.mode != "RGB" or image.size != tuple(entry["image_size"]):
                raise ValueError(f"invalid global image: {relative}")
    if {name: actual_counts[name] for name in counts} != counts:
        raise ValueError("incorrect global category counts")
    if {path.name for path in (root / "images").iterdir()} != expected_images:
        raise ValueError("global images and manifest differ")
    if [item["sample_id"] for item in metadata["samples"]] != [entry["sample_id"] for entry in entries]:
        raise ValueError("global provenance and manifest differ")
    return {
        "count": len(entries),
        "category_counts": counts,
        "seed": metadata["seed"],
    }
