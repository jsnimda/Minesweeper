import hashlib
import json
from pathlib import Path

from grid_geometry.phase.evaluate import REPORT_VERSION, evaluate
from grid_geometry.phase.train import dataset_identity
from grid_geometry.training import select_device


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
                    "metrics_sha256": file_hash(Path(__file__).with_name("metrics.py")),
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
