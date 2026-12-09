import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from grid_geometry.evaluation.evaluate import (
    COMPACT_REPORT_VERSION, LOCAL_ALIGNMENT, LOCAL_BOUNDARY_MARGIN, LOCAL_POLICY, REPORT_VERSION, SIDES, evaluate,
)
from grid_geometry.recognition.global_geometry import GlobalSettings
from grid_geometry.training.train import dataset_identity, checkpoint_occupancy_objective
from grid_geometry.dataset.targets import CRITICAL_REGION_DEFINITION
from grid_geometry.training.device import select_device
from grid_geometry.dataset.validation import _validate_dataset, validate_saved_dataset
from grid_geometry.models.factory import checkpoint_spec
from grid_geometry.paths import _directory_name

HISTORICAL_EVALUATOR_SHA256 = {
    "312928b6615db2a4d236acbe94ac9381be4b8c95f0b7c942e15ac918d5a8c92f",
    "408d63c0bddf9465831a0d0660b3cd5305c94aebb9eb37ce9da59aa53f2efb25",
    "d69abeea305aa88c2afbdbf5173af0b3db635de5972429174e65031824737005",
    "f0c11462cd36ed531f2d63b147a5863fdafa77a968bc42b0233f35c7b1f59b82",
}
PRE_M7_FINGERPRINT = (
    '71751d860f8a0b7d4c7d7bbfc8440543bdcc1bf87c4d649717c04ca7dcf18c0b',
    '19da704d6f52868df35179ca1b645e4a3e3e5da8bef6c31d525cc1e0ede5e249',
)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def recognition_fingerprint():
    """Hash relative names and contents, independent of checkout location."""
    package = Path(__file__).parents[1]
    paths = sorted((package / "recognition").glob("*.py"))
    paths += [package / name for name in ("representation.py", "spatial.py", "preprocessing.py", "geometry.py")]
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(package)).encode("utf-8") + b"\0")
        digest.update(bytes.fromhex(file_hash(path)))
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
                or ("performance_sha256" in metadata
                    and metadata["performance_sha256"] != file_hash(destination / "report.performance.json"))
                or not isinstance(result, dict) or not all(k in result for k in required)):
            raise ValueError("metadata or report does not match")
        return result
    except (OSError, ValueError, TypeError) as error:
        raise ValueError(f"Incomplete, legacy, or incompatible evaluation at {destination}. {hint}") from error


def _recognition_record_valid(record, global_geometry):
    if not isinstance(record, dict) or (record.get("positive") and "equivalent_boundaries" not in record
                                        and (global_geometry or record.get("local_policy") != LOCAL_POLICY)):
        return False
    if global_geometry:
        return isinstance(record.get("global"), dict) and "local_accepted" in record["global"]
    sides = record.get("local_boundaries")
    return ("global" not in record and isinstance(sides, dict) and set(sides) == set(SIDES)
            and all(isinstance(side, dict) and {"eligible", "central", "position", "integer_error", "exact"} <= side.keys()
                    for side in sides.values()))


def _recognition_report_valid(report, global_strategy):
    if global_strategy is not None:
        return report.get("global_geometry_single_crop", {}).get("strategy", "d7.5") == global_strategy
    summary = report.get("local_boundaries")
    if report.get("report_version") == COMPACT_REPORT_VERSION:
        if (report.get("local_policy") != LOCAL_POLICY
                or report.get("local_geometry_criteria", {}).get("lattice_alignment") != LOCAL_ALIGNMENT
                or any(r.get("local_policy") != LOCAL_POLICY for r in report.get("records", ()))):
            return False
    return ("global_geometry_single_crop" not in report and isinstance(summary, dict)
            and {"all", "central", "by_direction", "negative"} <= summary.keys())


def require_evaluation_identity(settings, checkpoint, dataset_root, training_identity):
    """Ensure sibling reports refer to the same checkpoint and dataset."""
    if (Path(settings["dataset_root"]).resolve() != Path(dataset_root).resolve()
            or settings["checkpoint_sha256"] != file_hash(checkpoint)
            or ("checkpoint" in settings and Path(settings["checkpoint"]).resolve() != Path(checkpoint).resolve())
            or ("training_dataset_identity" in settings and settings["training_dataset_identity"] != training_identity)):
        raise ValueError("Evaluation siblings use different inputs; choose a different evaluation name")


def evaluate_run(run, *, device, limit=None, seed=42, evaluation_root=None, checkpoint_path=None, splits=("val", "test"), fresh=False, global_strategy="d7.5", progress=True):
    """Evaluate or reuse splits; None selects direct local boundary evaluation.

    The legacy strategy argument remains supported until notebook migration.
    Fresh reserves a new root before inference, or adds splits to a validated global-only root.
    """
    global_geometry = global_strategy is not None
    recognition_settings = (asdict(GlobalSettings(strategy=global_strategy)) if global_geometry else {
        "strategy": None,
        "physical_boundary_central_margin": LOCAL_BOUNDARY_MARGIN,
        "local_policy": LOCAL_POLICY,
        "lattice_alignment": LOCAL_ALIGNMENT,
    })
    recognition_key = "global_geometry_single_crop" if global_geometry else "local_boundaries"
    fingerprint = recognition_fingerprint()
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits) or any(s not in ("val", "test") for s in splits):
        raise ValueError("splits must contain distinct validation or test splits")
    best_path, saved_root = checkpoint_path or run.best_path, run.dataset_root
    if limit is not None and (type(limit) is not int or limit <= 0):
        raise ValueError("limit must be positive or None")
    evaluation_root = Path(evaluation_root) if evaluation_root is not None else run.directory / "evaluation"
    if fresh:
        if evaluation_root.is_dir() and not evaluation_root.is_symlink() and set(p.name for p in evaluation_root.iterdir()) == {"global"}:
            from .global_evaluate import load_saved_global_evaluation

            global_report = load_saved_global_evaluation(evaluation_root)
            require_evaluation_identity(global_report["settings"], best_path, saved_root, run.training_dataset_identity)
        else:
            evaluation_root.mkdir(parents=True, exist_ok=False)
    elif evaluation_root != run.directory / "evaluation" and evaluation_root.exists():
        if (any(not (evaluation_root / split).is_dir() for split in splits)
                or any((evaluation_root / split).exists() for split in ("val", "test") if split not in splits)):
            raise ValueError(f"Incomplete evaluation at {evaluation_root}; preserve it and choose a different evaluation name")
    objective = checkpoint_occupancy_objective(torch.load(best_path, map_location='cpu', weights_only=False))
    reports = {}
    for split in splits:
        destination = evaluation_root / split
        expected = {"schema": 3, "occupancy_objective": objective,
                    "critical_region": CRITICAL_REGION_DEFINITION, "checkpoint_sha256": file_hash(best_path),
                    "dataset_root": str(saved_root), "dataset_identity": dataset_identity(saved_root),
                    "inventory": inventory([p for p in (saved_root / split).glob("*") if p.suffix in (".png", ".json")], saved_root),
                    "split": split, "limit": limit, "seed": seed,
                    "device": str(select_device(device)), "global_geometry": global_geometry,
                    "global_strategy": global_strategy, "recognition_settings": recognition_settings,
                    "recognition_sha256": fingerprint,
                    "evaluator_sha256": file_hash(Path(__file__).with_name("evaluate.py")),
                    "metrics_sha256": file_hash(Path(__file__).parents[1] / "training" / "metrics.py"),
                    "equivalent_boundaries_sha256": file_hash(Path(__file__).parents[1] / "dataset" / "equivalent_boundaries.py")}
        if evaluation_root != run.directory / "evaluation":
            expected["checkpoint"] = str(best_path)
            expected["training_dataset_identity"] = run.training_dataset_identity
        if destination.exists():
            report = read_completed(destination, expected, ("records", "sample_ids", "target_metrics", "geometry", recognition_key))
            if (not _recognition_report_valid(report, global_strategy)
                    or any(not isinstance(group, dict) or group.get("occupancy_objective") != objective
                           or "occupancy_balanced_bce" not in group
                           or not isinstance(group.get("occupancy_regions"), dict)
                           or set(group["occupancy_regions"]) != {"whole", "critical", "noncritical"}
                           for group in (report.get("target_metrics", {}).get(name) for name in ("all", "positive", "negative")))
                    or report.get("report_version") != (REPORT_VERSION if global_geometry else COMPACT_REPORT_VERSION)
                    or report.get("split") != split or not isinstance(report["records"], list)
                    or not isinstance(report["sample_ids"], list)
                    or not all(k in report.get("target_metrics", {}).get("all", {}).get("occupancy_confusion", {}) for k in ("tp", "fp", "fn", "tn"))
                    or len(report["records"]) != len(report["sample_ids"])
                    or any(not _recognition_record_valid(r, global_geometry) for r in report["records"])):
                raise ValueError(f"Incomplete evaluation report at {destination}; preserve it by moving the directory elsewhere or choose a different evaluation name")
            print(f"Loaded evaluation: {destination}")
        else:
            destination.mkdir(parents=True, exist_ok=False)
            print(f"Evaluation destination: {destination}")
            report = evaluate(best_path, saved_root, split=split, device=device,
                              limit=limit, seed=seed,
                              output=destination / "report.json", global_geometry=global_geometry,
                              global_strategy=global_strategy if global_geometry else "d7.5",
                              progress=progress)
            metadata = {"settings": expected, "report_sha256": file_hash(destination / "report.json")}
            performance_path = destination / "report.performance.json"
            if performance_path.is_file():
                metadata["performance_sha256"] = file_hash(performance_path)
            (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        reports[split] = report
    return reports


def load_saved_evaluation(evaluation_root):
    """Inspect saved split reports using their own settings, without model or device setup.

    Identity checks use the dataset's lightweight saved configuration, manifest
    fingerprint, and file inventories; dense targets and images are not loaded.
    """
    root = Path(evaluation_root)
    if any((root / split).exists() and not (root / split).is_dir() for split in ("val", "test")):
        raise ValueError(f"Incomplete saved evaluation at {root}")
    splits = tuple(split for split in ("val", "test") if (root / split).is_dir())
    if not splits:
        raise ValueError(f"No saved evaluation splits at {root}")
    reports, settings_by_split, performance = {}, {}, {}
    common = None
    verified_dataset = None
    verified_checkpoint = None
    for split in splits:
        destination = root / split
        try:
            metadata = json.loads((destination / "metadata.json").read_text())
            settings = metadata["settings"]
            required = {
                "schema", "checkpoint_sha256", "dataset_root", "dataset_identity", "inventory",
                "split", "limit", "seed", "device", "global_geometry", "evaluator_sha256",
                "metrics_sha256", "equivalent_boundaries_sha256",
            }
            named = {"checkpoint", "training_dataset_identity"}
            recognition_keys = {"global_strategy", "recognition_settings", "recognition_sha256"}
            regional_keys = {"occupancy_objective", "critical_region"}
            allowed = (required, required | named, required | recognition_keys, required | named | recognition_keys)
            if not isinstance(settings, dict) or set(settings) not in (*allowed, *(item | regional_keys for item in allowed)):
                raise ValueError("unsupported evaluation settings")
            if (settings["schema"] != 3 or settings["split"] != split
                    or type(settings["global_geometry"]) is not bool
                    or not isinstance(settings["device"], str)
                    or type(settings["seed"]) is not int
                    or (settings["limit"] is not None
                        and (type(settings["limit"]) is not int or settings["limit"] <= 0))):
                raise ValueError("invalid evaluation settings")
            current_evaluator = file_hash(Path(__file__).with_name("evaluate.py"))
            historical_pair = (settings["evaluator_sha256"], settings["metrics_sha256"]) == PRE_M7_FINGERPRINT
            if not historical_pair and settings["evaluator_sha256"] not in HISTORICAL_EVALUATOR_SHA256 | {current_evaluator}:
                raise ValueError("incompatible evaluator")
            if ((not historical_pair and settings["metrics_sha256"] != file_hash(Path(__file__).parents[1] / "training" / "metrics.py"))
                    or settings["equivalent_boundaries_sha256"] != file_hash(Path(__file__).parents[1] / "dataset" / "equivalent_boundaries.py")):
                raise ValueError("incompatible metric implementation")
            global_geometry = settings["global_geometry"]
            recognition_key = "global_geometry_single_crop" if global_geometry else "local_boundaries"
            report = read_completed(destination, settings, (
                "records", "sample_ids", "target_metrics", "geometry", recognition_key,
            ))
            strategy = report.get("global_geometry_single_crop", {}).get("strategy", "d7.5") if global_geometry else None
            if global_geometry and strategy not in ("d7.5", "d7.6", "boundary_aware", "joint_boundary"):
                raise ValueError("unknown saved strategy")
            if not global_geometry and (settings.get("global_strategy", "missing") is not None
                    or not _recognition_report_valid(report, None)
                    or settings.get("recognition_settings") != {
                        "strategy": None, "physical_boundary_central_margin": LOCAL_BOUNDARY_MARGIN,
                        **({"local_policy": LOCAL_POLICY, "lattice_alignment": LOCAL_ALIGNMENT}
                           if report.get("local_policy") == LOCAL_POLICY else {}),
                    }):
                raise ValueError("inconsistent local boundary settings")
            if "global_strategy" in settings:
                if (settings["global_strategy"] != strategy
                        or not isinstance(settings["recognition_settings"], dict)
                        or settings["recognition_settings"].get("strategy") != strategy
                        or not isinstance(settings["recognition_sha256"], str)
                        or len(settings["recognition_sha256"]) != 64):
                    raise ValueError("inconsistent recognition settings")
            dataset_root = Path(settings["dataset_root"])
            dataset_key = (str(dataset_root), settings["dataset_identity"])
            if verified_dataset is None:
                dataset_config = validate_saved_dataset(dataset_root)
                if dataset_identity(dataset_root) != settings["dataset_identity"]:
                    raise ValueError("dataset identity changed")
                verified_dataset = (dataset_key, dataset_config)
            elif verified_dataset[0] != dataset_key:
                raise ValueError("split datasets differ")
            else:
                dataset_config = verified_dataset[1]
            paths = [p for p in (dataset_root / split).glob("*") if p.suffix in (".png", ".json")]
            if inventory(paths, dataset_root) != settings["inventory"]:
                raise ValueError("dataset inventory changed")
            names = sorted(p.stem for p in paths if p.suffix == ".png")
            annotations = {p.stem for p in paths if p.suffix == ".json"}
            if not names or set(names) != annotations or len(names) != dataset_config[split]:
                raise ValueError("incomplete dataset split")
            indices = np.sort(np.random.default_rng(settings["seed"]).choice(
                len(names), min(settings["limit"] or len(names), len(names)), replace=False,
            ))
            sample_ids = [names[int(index)] for index in indices]
            records = report["records"]
            if (report.get("report_version") != (COMPACT_REPORT_VERSION if report.get("local_policy") == LOCAL_POLICY else REPORT_VERSION)
                    or report.get("split") != split
                    or report.get("dataset_root") != settings["dataset_root"]
                    or report.get("subset_limit") != settings["limit"]
                    or report.get("subset_seed") != settings["seed"]
                    or report["sample_ids"] != sample_ids or not isinstance(records, list)
                    or [r.get("sample_id") for r in records] != sample_ids
                    or any(not _recognition_record_valid(r, global_geometry) for r in records)
                    or not all(k in report.get("target_metrics", {}).get("all", {}).get("occupancy_confusion", {})
                               for k in ("tp", "fp", "fn", "tn"))):
                raise ValueError("incomplete or inconsistent report")
            checkpoint = Path(settings.get("checkpoint", report["checkpoint"]))
            if str(checkpoint) != report["checkpoint"]:
                raise ValueError("checkpoint identity changed")
            checkpoint_key = (str(checkpoint), settings["checkpoint_sha256"], settings.get("training_dataset_identity"))
            if verified_checkpoint is None:
                if file_hash(checkpoint) != settings["checkpoint_sha256"]:
                    raise ValueError("checkpoint identity changed")
                last = torch.load(checkpoint.parent / "last.pt", map_location="cpu", weights_only=False)
                selected = last if checkpoint.name == "last.pt" else torch.load(checkpoint, map_location="cpu", weights_only=False)
                if (checkpoint.name not in ("best.pt", "last.pt") or checkpoint_spec(last) != checkpoint_spec(selected)
                        or not isinstance(last.get("config"), dict) or not last["config"].get("dataset_root")
                        or not isinstance(last.get("dataset_identity"), str) or not last["dataset_identity"]
                        or selected.get("dataset_identity") != last["dataset_identity"]
                        or ("training_dataset_identity" in settings
                            and settings["training_dataset_identity"] != last["dataset_identity"])):
                    raise ValueError("checkpoint training identity or architecture changed")
                if "occupancy_objective" in settings and (
                        settings["occupancy_objective"] != checkpoint_occupancy_objective(selected)
                        or settings["critical_region"] != CRITICAL_REGION_DEFINITION):
                    raise ValueError("checkpoint supervision differs")
                verified_checkpoint = checkpoint_key
            elif verified_checkpoint != checkpoint_key:
                raise ValueError("split checkpoints differ")
            common_settings = {key: value for key, value in settings.items() if key not in ("split", "inventory")}
            if common is not None and common_settings != common:
                raise ValueError("split settings differ")
            common = common_settings
            performance_path = destination / "report.performance.json"
            if "performance_sha256" in metadata:
                if file_hash(performance_path) != metadata["performance_sha256"]:
                    raise ValueError("performance record changed")
                detail = json.loads(performance_path.read_text())
                durations = detail.get("durations")
                if (detail.get("schema_version") != 1 or detail.get("samples") != len(sample_ids)
                        or not isinstance(durations, dict)
                        or set(durations) != {"preparation", "sample_loading", "inference", "target_metrics",
                                              "local_recognition", "global_recognition", "report", "overhead"}
                        or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0
                               for v in [detail.get("seconds"), *durations.values()])):
                    raise ValueError("invalid performance record")
                seconds = detail["seconds"]
                throughput = detail.get("samples_per_second")
                if (not math.isclose(sum(durations.values()), seconds, rel_tol=1e-9, abs_tol=1e-9)
                        or (seconds == 0 and throughput is not None)
                        or (seconds > 0 and (type(throughput) not in (int, float)
                                             or not math.isclose(throughput, len(sample_ids) / seconds, rel_tol=1e-9)))):
                    raise ValueError("inconsistent performance record")
                performance[split] = detail
            else:
                performance[split] = None
            reports[split] = report
            settings_by_split[split] = settings
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"Incomplete or incompatible evaluation at {destination}; preserve it and choose a different evaluation name") from error
    architecture, parameters = checkpoint_spec(selected)
    return {
        "reports": reports,
        "settings": settings_by_split,
        "performance": performance,
        "dataset_config": dataset_config,
        "checkpoint_path": checkpoint,
        "architecture": architecture,
        "architecture_parameters": parameters,
        "training_dataset_identity": last["dataset_identity"],
    }


def load_evaluation_run(runs_dir, run_name, dataset_root, checkpoint="best"):
    """Load a supported checkpoint against an independently selected dataset."""
    from ..models.factory import load_checkpoint_model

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
    if checkpoint_occupancy_objective(state) != checkpoint_occupancy_objective(selected):
        raise ValueError("Selected and last checkpoints have different occupancy objectives")
    model = load_checkpoint_model(selected)
    root = Path(dataset_root).resolve()
    verification, dataset_config = _validate_dataset(root)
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
