import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import ultralytics
import yaml
from ultralytics import YOLO

from grid_detection.dataset.yolo import YOLO_CLASSES
from grid_detection.dataset.validation import validate_descriptor_path, validate_saved_dataset
from grid_detection.training import validate_directory_name
from grid_detection.research import EVALUATIONS_DIR


@dataclass
class EvaluationRun:
    directory: Path
    args: dict
    dataset_root: Path
    data_yaml: Path
    records: list
    best_path: Path
    last_path: Path
    dataset_config: dict


def load_evaluation_run(runs_dir, run_name, *, dataset_root=None):
    """Load only the selected dataset and the metadata needed for evaluation."""
    validate_directory_name(run_name, "run")
    directory = Path(runs_dir) / run_name
    saved = json.loads((directory / "experiment.json").read_text())
    args = yaml.safe_load((directory / "args.yaml").read_text())
    if saved["dataset_config"].get("classes") != list(YOLO_CLASSES):
        raise ValueError("Saved training dataset has incompatible classes")
    original_root = Path(saved["dataset_path"]).resolve()
    root = original_root if dataset_root is None else Path(dataset_root).resolve()
    config = validate_saved_dataset(root)
    validate_descriptor_path(root)
    if root == original_root and config != saved["dataset_config"]:
        raise ValueError("Current dataset configuration differs from the configuration saved with this run")
    records = [json.loads(line) for line in (root / "manifest.jsonl").read_text().splitlines() if line.strip()]
    return EvaluationRun(directory, args, root, root / "data.yaml", records,
                         directory / "weights" / "best.pt", directory / "weights" / "last.pt", config)


def evaluation_settings(run, *, imgsz=None, batch=None, workers=None):
    """Resolve explicit overrides against the saved Ultralytics training arguments."""
    settings = {key: run.args[key] if value is None else value
                for key, value in (("imgsz", imgsz), ("batch", batch), ("workers", workers))}
    if any(type(settings[key]) is not int or settings[key] <= 0 for key in ("imgsz", "batch")):
        raise ValueError("Evaluation image size and batch must be positive integers")
    if type(settings["workers"]) is not int or settings["workers"] < 0:
        raise ValueError("Evaluation workers must be a nonnegative integer")
    return settings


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
    hint = (f"Preserve the existing directory by moving it elsewhere, then rerun: {destination}")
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


def evaluate_run(run, *, device, checkpoint="best", destination=None, evaluations_dir=None,
                 legacy=False, legacy_name=None, imgsz=None, batch=None, workers=None):
    """Evaluate in a named destination, or read existing run-local reports in legacy mode."""
    if checkpoint not in ("best", "last"):
        raise ValueError("checkpoint must be 'best' or 'last'")
    best_path = run.best_path if checkpoint == "best" else run.last_path
    saved_root, saved_yaml = run.dataset_root, run.data_yaml
    saved_args = evaluation_settings(run, imgsz=imgsz, batch=batch, workers=workers)
    if not best_path.is_file():
        raise FileNotFoundError(best_path)
    if legacy:
        if destination is not None or evaluations_dir is not None:
            raise ValueError("Legacy reports do not use a new evaluation destination")
        evaluation_root = run.directory / "evaluation"
        if legacy_name is not None:
            validate_directory_name(legacy_name, "legacy evaluation")
            if legacy_name in {"val", "test"}:
                raise ValueError("Invalid legacy evaluation name")
            evaluation_root = evaluation_root / legacy_name
    else:
        if legacy_name is not None:
            raise ValueError("legacy_name requires legacy=True")
        destination = destination if destination is not None else f"{run.directory.name}_{checkpoint}_on_{saved_root.name}"
        validate_directory_name(destination, "evaluation")
        evaluation_root = Path(evaluations_dir if evaluations_dir is not None else EVALUATIONS_DIR) / destination
    reports = {}
    config = getattr(run, "dataset_config", None)
    splits = [split for split in ("val", "test") if config is None or config.get(split, 0) > 0]
    if not splits:
        raise ValueError("Dataset has no validation or test samples to evaluate")
    for split in splits:
        destination = evaluation_root / split
        expected = {"schema": 1, "checkpoint_sha256": file_hash(best_path),
                    "dataset_root": str(saved_root), "dataset_config_sha256": file_hash(saved_root / "config.json"),
                    "manifest_sha256": file_hash(saved_root / "manifest.jsonl"),
                    "data_yaml_sha256": file_hash(saved_yaml),
                    "inventory": inventory(list((saved_root / "images" / split).glob("*.png")) +
                                           list((saved_root / "labels" / split).glob("*.txt")), saved_root),
                    "split": split, "imgsz": saved_args["imgsz"], "batch": saved_args["batch"],
                    "workers": saved_args["workers"], "device": device, "plots": True,
                    "ultralytics": ultralytics.__version__}
        if destination.exists():
            report = read_completed(destination, expected, ("aggregate", "per_class", "counts", "timing_ms_per_image"))
            print(f"Loaded evaluation: {destination}")
        else:
            if legacy:
                raise FileNotFoundError(f"No historical evaluation at {destination}")
            destination.mkdir(parents=True, exist_ok=False)
            print(f"Evaluation destination: {destination}")
            metrics = YOLO(str(best_path)).val(data=str(saved_yaml), split=split, imgsz=saved_args["imgsz"],
                                batch=saved_args["batch"], device=device, workers=saved_args["workers"],
                                project=str(evaluation_root), name=split, exist_ok=True, plots=True)
            box = metrics.box
            classes = {}
            for i, cls in enumerate(box.ap_class_index):
                precision, recall, ap50, ap = box.class_result(i)
                classes[YOLO_CLASSES[int(cls)]] = dict(precision=float(precision), recall=float(recall),
                    ap50=float(ap50), ap75=float(box.all_ap[i, 5]), ap50_95=float(ap))
            report = {"aggregate": dict(precision=float(box.mp), recall=float(box.mr), map50=float(box.map50),
                                        map75=float(box.map75), map50_95=float(box.map)),
                      "per_class": classes,
                      "counts": {"images": len(list((saved_root / "images" / split).glob("*.png"))),
                                 "instances_per_class": [int(x) for x in metrics.nt_per_class],
                                 "images_per_class": [int(x) for x in metrics.nt_per_image]},
                      "timing_ms_per_image": {k: float(v) for k, v in metrics.speed.items()}}
            (destination / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            (destination / "metadata.json").write_text(json.dumps({"settings": expected, "report_sha256": file_hash(destination / "report.json")}, indent=2) + "\n")
        reports[split] = report
    return reports
