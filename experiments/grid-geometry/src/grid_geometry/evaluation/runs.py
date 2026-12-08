import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from grid_geometry.evaluation.evaluate import REPORT_VERSION, evaluate
from grid_geometry.training.train import dataset_identity
from grid_geometry.training.device import select_device
from grid_geometry.dataset.validation import validate_dataset, validate_saved_dataset
from grid_geometry.models.factory import checkpoint_spec
from grid_geometry.paths import _directory_name


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inventory(paths, root):
    return [[str(p.relative_to(root)), p.stat().st_size, p.stat().st_mtime_ns]
            for p in sorted(paths) if p.is_file()]


def read_completed(destination, expected, required):
    hint = (f"Preserve the existing directory by moving it elsewhere, or choose a different evaluation name: {destination}")
    try:
        metadata = json.loads((destination / "metadata.json").read_text())
        result = json.loads((destination / "report.json").read_text())
        if (not isinstance(metadata, dict) or metadata.get("settings") != expected
                or metadata.get("report_sha256") != file_hash(destination / "report.json")
                or not isinstance(result, dict) or not all(k in result for k in required)):
            raise ValueError("metadata or report does not match")
        return result
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"Incomplete, legacy, or incompatible evaluation at {destination}. {hint}") from error


def evaluate_run(run, *, device, limit=None, seed=42, evaluation_root=None, checkpoint_path=None, splits=("val", "test")):
    """Evaluate or reuse the requested nonempty splits for a loaded run."""
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits) or any(s not in ("val", "test") for s in splits):
        raise ValueError("splits must contain distinct validation or test splits")
    best_path, saved_root = checkpoint_path or run.best_path, run.dataset_root
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be positive or None")
    evaluation_root = Path(evaluation_root) if evaluation_root is not None else run.directory / "evaluation"
    if evaluation_root != run.directory / "evaluation" and evaluation_root.exists():
        if (any(not (evaluation_root / split).is_dir() for split in splits)
                or any((evaluation_root / split).exists() for split in ("val", "test") if split not in splits)):
            raise ValueError(f"Incomplete evaluation at {evaluation_root}; preserve it and choose a different evaluation name")
    reports = {}
    for split in splits:
        destination = evaluation_root / split
        expected = {"schema": 3, "checkpoint_sha256": file_hash(best_path),
                    "dataset_root": str(saved_root), "dataset_identity": dataset_identity(saved_root),
                    "inventory": inventory([p for p in (saved_root / split).glob("*") if p.suffix in (".png", ".json")], saved_root),
                    "split": split, "limit": limit, "seed": seed,
                    "device": str(select_device(device)), "global_geometry": True,
                    "evaluator_sha256": file_hash(Path(__file__).with_name("evaluate.py")),
                    "metrics_sha256": file_hash(Path(__file__).parents[1] / "training" / "metrics.py"),
                    "equivalent_boundaries_sha256": file_hash(Path(__file__).parents[1] / "dataset" / "equivalent_boundaries.py")}
        if evaluation_root != run.directory / "evaluation":
            expected["checkpoint"] = str(best_path)
            expected["training_dataset_identity"] = run.training_dataset_identity
        if destination.exists():
            report = read_completed(destination, expected, ("records", "sample_ids", "target_metrics", "geometry", "global_geometry_single_crop"))
            if (report.get("report_version") != REPORT_VERSION or report.get("split") != split or not isinstance(report["records"], list)
                    or not isinstance(report["sample_ids"], list)
                    or not all(k in report.get("target_metrics", {}).get("all", {}).get("occupancy_confusion", {}) for k in ("tp", "fp", "fn", "tn"))
                    or len(report["records"]) != len(report["sample_ids"])
                    or any(not isinstance(r, dict) or not isinstance(r.get("global"), dict) or "local_accepted" not in r["global"]
                           or (r.get("positive") and "equivalent_boundaries" not in r) for r in report["records"])):
                raise ValueError(f"Incomplete evaluation report at {destination}; preserve it by moving the directory elsewhere or choose a different evaluation name")
            print(f"Loaded evaluation: {destination}")
        else:
            destination.mkdir(parents=True, exist_ok=False)
            print(f"Evaluation destination: {destination}")
            report = evaluate(best_path, saved_root, split=split, device=device,
                              limit=limit, seed=seed,
                              output=destination / "report.json", global_geometry=True)
            (destination / "metadata.json").write_text(json.dumps({"settings": expected, "report_sha256": file_hash(destination / "report.json")}, indent=2) + "\n")
        reports[split] = report
    return reports


def load_evaluation_run(runs_dir, run_name, dataset_root, checkpoint="best"):
    """Load an axial checkpoint against an independent pixel-coverage dataset."""
    from ..models.factory import AXIAL_MODEL_ID, load_checkpoint_model

    _directory_name(run_name, "run")
    if checkpoint not in ("best", "last"):
        raise ValueError("checkpoint must be 'best' or 'last'")
    directory = (Path(runs_dir) / run_name).resolve()
    last_path, best_path = directory / "last.pt", directory / "best.pt"
    if not last_path.is_file():
        raise FileNotFoundError(last_path)
    selected_path = directory / f"{checkpoint}.pt"
    if not selected_path.is_file():
        raise FileNotFoundError(selected_path)
    state = torch.load(last_path, map_location="cpu", weights_only=False)
    selected = state if checkpoint == "last" else torch.load(selected_path, map_location="cpu", weights_only=False)
    config = state.get("config")
    if not isinstance(config, dict) or not config.get("dataset_root"):
        raise ValueError("Saved checkpoint lacks dataset configuration")
    identity = state.get("dataset_identity")
    if not isinstance(identity, str) or not identity or selected.get("dataset_identity") != identity:
        raise ValueError("Checkpoint training dataset identity is missing or inconsistent")
    spec = checkpoint_spec(state)
    if checkpoint_spec(selected) != spec:
        raise ValueError("Selected and last checkpoints have different architectures")
    if spec[0] != AXIAL_MODEL_ID:
        raise ValueError("Standalone evaluation requires PhaseGridUNetAxial")
    model = load_checkpoint_model(selected)
    root = Path(dataset_root).resolve()
    dataset_config = validate_saved_dataset(root)
    if tuple(dataset_config.get("input_size", ())) != (384, 384):
        raise ValueError("This workflow requires the model-compatible 384 x 384 input size")
    verification = validate_dataset(root)
    if not any(verification["split_counts"][split] for split in ("val", "test")):
        raise ValueError("Evaluation dataset has no nonempty validation or test split")
    return SavedEvaluationRun(directory, last_path, best_path, selected_path, state, selected,
                              config, root, dataset_config, identity, dataset_identity(root), model)


@dataclass
class SavedEvaluationRun:
    directory: Path
    last_path: Path
    best_path: Path
    checkpoint_path: Path
    state: dict
    selected_state: dict
    config: dict
    dataset_root: Path
    dataset_config: dict
    training_dataset_identity: str
    evaluation_dataset_identity: str
    model: object
