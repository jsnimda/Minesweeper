import json
from types import SimpleNamespace

import numpy as np
import pytest

from grid_geometry.evaluation import runs as evaluation_runs


def regional_metrics():
    group = {"occupancy_objective": "masked_bce", "occupancy_balanced_bce": None,
             "occupancy_regions": {"whole": None, "critical": None, "noncritical": None},
             "occupancy_confusion": {"tp": 0, "fp": 0, "fn": 0, "tn": 0}}
    return {name: dict(group) for name in ("all", "positive", "negative")}


@pytest.fixture
def evaluation_run(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    for split in ("val", "test"):
        (root / split).mkdir(parents=True)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"weights")
    run = SimpleNamespace(directory=tmp_path / "run", best_path=checkpoint, dataset_root=root)
    calls = []
    monkeypatch.setattr(evaluation_runs.torch, "load", lambda *args, **kwargs: {"config": {}})
    def evaluate(checkpoint, root, *, split, output, **kwargs):
        calls.append(split)
        report = {"report_version": evaluation_runs.REPORT_VERSION, "split": split, "records": [{"global": {"local_accepted": False}}], "sample_ids": ["one"],
                  "target_metrics": regional_metrics(), "geometry": {}, "global_geometry_single_crop": {}}
        output.write_text(json.dumps(report))
        return report
    monkeypatch.setattr(evaluation_runs, "evaluate", evaluate)
    monkeypatch.setattr(evaluation_runs, "dataset_identity", lambda root: {"dataset": "identity"})
    monkeypatch.setattr(evaluation_runs, "select_device", lambda device: device)
    return run, calls


def test_reuse_and_reject_changed_identity(evaluation_run):
    run, calls = evaluation_run
    first = evaluation_runs.evaluate_run(run, device="cpu")
    assert calls == ["val", "test"]
    assert evaluation_runs.evaluate_run(run, device="cpu") == first
    assert calls == ["val", "test"]
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu", seed=43)
    assert calls == ["val", "test"]


def test_previous_evaluator_fingerprint_is_rejected(evaluation_run):
    run, calls = evaluation_run
    evaluation_runs.evaluate_run(run, device="cpu")
    path = run.directory / "evaluation" / "val" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["evaluator_sha256"] = "previous implementation"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu")
    assert calls == ["val", "test"]


@pytest.mark.parametrize("damage", ["missing_metadata", "missing_report", "changed_report", "missing_global"])
def test_reject_incomplete_or_corrupt_report(evaluation_run, damage):
    run, calls = evaluation_run
    evaluation_runs.evaluate_run(run, device="cpu")
    directory = run.directory / "evaluation" / "val"
    if damage == "missing_metadata":
        (directory / "metadata.json").unlink()
    elif damage == "missing_report":
        (directory / "report.json").unlink()
    elif damage == "changed_report":
        (directory / "report.json").write_text('{}')
    else:
        report_path = directory / "report.json"
        report = json.loads(report_path.read_text())
        del report["records"][0]["global"]
        report_path.write_text(json.dumps(report))
        metadata_path = directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["report_sha256"] = evaluation_runs.file_hash(report_path)
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incomplete|Incomplete"):
        evaluation_runs.evaluate_run(run, device="cpu")
    assert calls == ["val", "test"]


def test_legacy_schema_is_preserved_and_rejected(evaluation_run):
    run, calls = evaluation_run
    evaluation_runs.evaluate_run(run, device="cpu")
    path = run.directory / "evaluation" / "val" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["schema"] = 1
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="moving it elsewhere"):
        evaluation_runs.evaluate_run(run, device="cpu")
    assert json.loads(path.read_text())["settings"]["schema"] == 1
    assert calls == ["val", "test"]


def test_outdated_report_version_is_preserved_and_rejected(evaluation_run):
    run, calls = evaluation_run
    evaluation_runs.evaluate_run(run, device="cpu")
    directory = run.directory / "evaluation" / "val"
    path = directory / "report.json"
    report = json.loads(path.read_text())
    report.pop("report_version")
    path.write_text(json.dumps(report))
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["report_sha256"] = evaluation_runs.file_hash(path)
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation_runs.evaluate_run(run, device="cpu")
    assert "report_version" not in json.loads(path.read_text())
    assert calls == ["val", "test"]


def test_named_evaluation_selects_last_and_reuses(evaluation_run, tmp_path):
    run, calls = evaluation_run
    run.training_dataset_identity = "training identity"
    last = tmp_path / "last.pt"
    last.write_bytes(b"last weights")
    destination = tmp_path / "evaluations" / "independent"
    evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, checkpoint_path=last)
    metadata = json.loads((destination / "val" / "metadata.json").read_text())
    assert metadata["settings"]["checkpoint_sha256"] == evaluation_runs.file_hash(last)
    assert metadata["settings"]["training_dataset_identity"] == "training identity"
    evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, checkpoint_path=last)
    assert calls == ["val", "test"]
    last.write_bytes(b"changed")
    with pytest.raises(ValueError, match="different evaluation name"):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, checkpoint_path=last)
    assert not (run.directory / "evaluation").exists()


def test_named_incomplete_evaluation_is_preserved(evaluation_run, tmp_path):
    run, calls = evaluation_run
    run.training_dataset_identity = "training identity"
    destination = tmp_path / "evaluations" / "incomplete"
    (destination / "val").mkdir(parents=True)
    with pytest.raises(ValueError, match="different evaluation name"):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination)
    assert calls == []


def test_named_test_only_evaluation_reuse(evaluation_run, tmp_path):
    run, calls = evaluation_run
    run.training_dataset_identity = "training identity"
    destination = tmp_path / "evaluations" / "test_only"
    first = evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, splits=("test",))
    assert list(first) == ["test"]
    assert calls == ["test"]
    assert not (destination / "val").exists()
    assert evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, splits=("test",)) == first
    assert calls == ["test"]
    with pytest.raises(ValueError, match="different evaluation name"):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination)
    assert calls == ["test"]


@pytest.mark.parametrize("splits", [(), ("train",), ("test", "test")])
def test_invalid_evaluation_splits(evaluation_run, splits):
    run, calls = evaluation_run
    with pytest.raises(ValueError, match="splits"):
        evaluation_runs.evaluate_run(run, device="cpu", splits=splits)
    assert calls == []


def test_fresh_destination_is_reserved_before_inference(evaluation_run, tmp_path):
    run, calls = evaluation_run
    run.training_dataset_identity = "training identity"
    destination = tmp_path / "existing"
    destination.mkdir()
    with pytest.raises(FileExistsError):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, fresh=True)
    assert calls == []


@pytest.fixture
def inspectable_evaluation(tmp_path, monkeypatch):
    dataset = tmp_path / "independent"
    for split in ("train", "val", "test"):
        (dataset / split).mkdir(parents=True)
    for name in ("001", "002", "003"):
        for suffix in ("png", "json"):
            (dataset / "test" / f"{name}.{suffix}").write_text(name)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    for name in ("best.pt", "last.pt"):
        (run_dir / name).write_text(name)
    run = SimpleNamespace(
        directory=run_dir,
        best_path=run_dir / "best.pt",
        dataset_root=dataset,
        training_dataset_identity="training",
    )
    monkeypatch.setattr(evaluation_runs, "dataset_identity", lambda path: "independent")
    monkeypatch.setattr(evaluation_runs, "validate_saved_dataset", lambda path: {
        "train": 0, "val": 0, "test": 3,
    })
    monkeypatch.setattr(evaluation_runs, "select_device", lambda device: "cpu")
    monkeypatch.setattr(evaluation_runs, "checkpoint_spec", lambda state: ("model", {}))
    monkeypatch.setattr(evaluation_runs.torch, "load", lambda *args, **kwargs: {
        "dataset_identity": "training",
        "config": {"dataset_root": "original-training-dataset"},
    })
    def evaluate(checkpoint, root, *, split, output, limit, seed, **kwargs):
        names = ["001", "002", "003"]
        indices = np.sort(np.random.default_rng(seed).choice(3, limit or 3, replace=False))
        ids = [names[int(index)] for index in indices]
        report = {
            "report_version": evaluation_runs.REPORT_VERSION,
            "checkpoint": str(checkpoint),
            "dataset_root": str(root),
            "split": split,
            "subset_seed": seed,
            "subset_limit": limit,
            "sample_ids": ids,
            "records": [{"sample_id": name, "positive": False, "global": {"local_accepted": False}} for name in ids],
            "target_metrics": regional_metrics(),
            "geometry": {},
            "global_geometry_single_crop": {},
        }
        output.write_text(json.dumps(report))
        return report
    monkeypatch.setattr(evaluation_runs, "evaluate", evaluate)
    destination = tmp_path / "evaluation"
    evaluation_runs.evaluate_run(
        run, device="cpu", limit=1, seed=42, splits=("test",),
        evaluation_root=destination, fresh=True,
    )
    return destination, dataset, run


def test_inspect_test_only_subset_without_inference_or_device(inspectable_evaluation, monkeypatch):
    from grid_geometry.models import factory

    destination, _, _ = inspectable_evaluation
    def forbidden(*args, **kwargs):
        raise AssertionError("inspection must not evaluate or initialize a device")
    monkeypatch.setattr(evaluation_runs, "evaluate", forbidden)
    monkeypatch.setattr(evaluation_runs, "select_device", forbidden)
    monkeypatch.setattr(factory, "load_checkpoint_model", forbidden)
    result = evaluation_runs.load_saved_evaluation(destination)
    assert list(result["reports"]) == ["test"]
    assert len(result["reports"]["test"]["sample_ids"]) == 1
    assert result["settings"]["test"]["limit"] == 1
    assert result["performance"]["test"] is None


@pytest.mark.parametrize("damage", ["checkpoint", "dataset", "sample_ids", "evaluator"])
def test_saved_inspection_rejects_changed_provenance(inspectable_evaluation, damage):
    destination, dataset, run = inspectable_evaluation
    directory = destination / "test"
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if damage == "checkpoint":
        run.best_path.write_text("changed")
    elif damage == "dataset":
        (dataset / "test" / "001.png").write_text("changed")
    elif damage == "evaluator":
        metadata["settings"]["evaluator_sha256"] = "unknown"
        metadata_path.write_text(json.dumps(metadata))
    else:
        report_path = directory / "report.json"
        report = json.loads(report_path.read_text())
        report["sample_ids"] = ["999"]
        report_path.write_text(json.dumps(report))
        metadata["report_sha256"] = evaluation_runs.file_hash(report_path)
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.load_saved_evaluation(destination)


def test_historical_evaluator_remains_inspectable(inspectable_evaluation):
    destination, _, _ = inspectable_evaluation
    path = destination / "test" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["evaluator_sha256"] = next(iter(evaluation_runs.HISTORICAL_EVALUATOR_SHA256))
    path.write_text(json.dumps(metadata))
    assert evaluation_runs.load_saved_evaluation(destination)["performance"]["test"] is None


def test_saved_performance_and_hash_validation(inspectable_evaluation):
    destination, _, _ = inspectable_evaluation
    directory = destination / "test"
    path = directory / "report.performance.json"
    durations = {
        "preparation": 1.0,
        "sample_loading": 1.0,
        "inference": 1.0,
        "target_metrics": 1.0,
        "local_recognition": 1.0,
        "global_recognition": 1.0,
        "report": 1.0,
        "overhead": 1.0,
    }
    detail = {"schema_version": 1, "seconds": 8.0, "durations": durations,
              "samples": 1, "samples_per_second": 0.125}
    path.write_text(json.dumps(detail))
    metadata_path = directory / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["performance_sha256"] = evaluation_runs.file_hash(path)
    metadata_path.write_text(json.dumps(metadata))
    assert evaluation_runs.load_saved_evaluation(destination)["performance"]["test"] == detail
    path.write_text("{}")
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.load_saved_evaluation(destination)


def test_performance_accounting_and_throughput(monkeypatch):
    from grid_geometry.evaluation import evaluate as module

    monkeypatch.setattr(module.time, "perf_counter", lambda: 20.0)
    result = module.performance_record(10.0, {"preparation": 2.0, "inference": 5.0}, 4)
    assert result["seconds"] == 10.0
    assert result["durations"]["overhead"] == 3.0
    assert sum(result["durations"].values()) == result["seconds"]
    assert result["samples"] == 4
    assert result["samples_per_second"] == 0.4


def test_joint_settings_and_records_persist_and_reuse(inspectable_evaluation, monkeypatch, tmp_path):
    from dataclasses import asdict
    from grid_geometry.recognition.global_geometry import GlobalSettings

    _, _, run = inspectable_evaluation
    calls = []
    def evaluate(checkpoint, root, *, split, output, limit, seed, global_strategy, **kwargs):
        calls.append(global_strategy)
        name = "002"
        sides = {"left": {"eligible": True, "position": None, "confirmed": False,
                          "error_px": None, "error_cells": None}}
        report = {
            "report_version": evaluation_runs.REPORT_VERSION,
            "checkpoint": str(checkpoint),
            "dataset_root": str(root),
            "split": split,
            "subset_seed": seed,
            "subset_limit": limit,
            "sample_ids": [name],
            "records": [{"sample_id": name, "positive": False, "global": {
                "local_accepted": False,
                "joint_boundary": {"candidate": {"indices": [1, 1, 3, 3]}, "accepted_dimensions": None},
                "physical_boundaries": sides,
            }}],
            "target_metrics": regional_metrics(),
            "geometry": {},
            "global_geometry_single_crop": {"strategy": global_strategy, "physical_boundaries": {"eligible": 1}},
        }
        output.write_text(json.dumps(report))
        return report
    monkeypatch.setattr(evaluation_runs, "evaluate", evaluate)
    destination = tmp_path / "joint"
    reports = evaluation_runs.evaluate_run(
        run,
        device="cpu",
        limit=1,
        seed=42,
        splits=("test",),
        evaluation_root=destination,
        fresh=True,
        global_strategy="joint_boundary",
    )
    settings = json.loads((destination / "test" / "metadata.json").read_text())["settings"]
    assert settings["global_strategy"] == reports["test"]["global_geometry_single_crop"]["strategy"]
    assert settings["recognition_settings"] == asdict(GlobalSettings(strategy="joint_boundary"))
    assert settings["recognition_sha256"] == evaluation_runs.recognition_fingerprint()
    record = reports["test"]["records"][0]["global"]
    assert record["joint_boundary"]["accepted_dimensions"] is None
    assert record["physical_boundaries"]["left"]["error_px"] is None
    assert evaluation_runs.evaluate_run(
        run,
        device="cpu",
        limit=1,
        seed=42,
        splits=("test",),
        evaluation_root=destination,
        global_strategy="joint_boundary",
    ) == reports
    assert calls == ["joint_boundary"]
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu", limit=1, seed=42, splits=("test",),
                                     evaluation_root=destination, global_strategy="d7.5")
    monkeypatch.setattr(evaluation_runs, "recognition_fingerprint", lambda: "changed")
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu", limit=1, seed=42, splits=("test",),
                                     evaluation_root=destination, global_strategy="joint_boundary")


def test_historical_schema_loads_but_cannot_be_reused(inspectable_evaluation, monkeypatch):
    destination, _, run = inspectable_evaluation
    path = destination / "test" / "metadata.json"
    metadata = json.loads(path.read_text())
    settings = metadata["settings"]
    settings["evaluator_sha256"] = "f0c11462cd36ed531f2d63b147a5863fdafa77a968bc42b0233f35c7b1f59b82"
    for key in ("global_strategy", "recognition_settings", "recognition_sha256"):
        settings.pop(key)
    path.write_text(json.dumps(metadata))
    with monkeypatch.context() as context:
        def forbidden(*args, **kwargs):
            raise AssertionError("historical inspection must not construct current settings")
        context.setattr(evaluation_runs, "GlobalSettings", forbidden)
        loaded = evaluation_runs.load_saved_evaluation(destination)
    assert "recognition_settings" not in loaded["settings"]["test"]
    assert "recognition_sha256" not in loaded["settings"]["test"]
    assert "physical_boundaries" not in loaded["reports"]["test"]["global_geometry_single_crop"]
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu", limit=1, seed=42, splits=("test",),
                                     evaluation_root=destination)


def test_reuse_rejects_changed_effective_recognition_settings(evaluation_run):
    run, _ = evaluation_run
    evaluation_runs.evaluate_run(run, device="cpu")
    path = run.directory / "evaluation" / "val" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["recognition_settings"]["max_lattice_residual"] = .99
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu")


def test_fingerprint_changes_with_recognition_source(monkeypatch):
    original = evaluation_runs.file_hash
    before = evaluation_runs.recognition_fingerprint()
    def changed(path):
        if path.name == "joint_validation.py":
            return "ab" * 32
        return original(path)
    monkeypatch.setattr(evaluation_runs, "file_hash", changed)
    assert evaluation_runs.recognition_fingerprint() != before


def test_inspection_rejects_strategy_mismatch_and_missing_recognition_metadata(inspectable_evaluation):
    destination, _, _ = inspectable_evaluation
    path = destination / "test" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["settings"]["global_strategy"] = "joint_boundary"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.load_saved_evaluation(destination)
    metadata["settings"].pop("recognition_sha256")
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.load_saved_evaluation(destination)


def test_pre_m7_fingerprints_inspect_only(inspectable_evaluation):
    destination, _, run = inspectable_evaluation
    path = destination / "test" / "metadata.json"
    metadata = json.loads(path.read_text())
    settings = metadata["settings"]
    settings["evaluator_sha256"], settings["metrics_sha256"] = evaluation_runs.PRE_M7_FINGERPRINT
    settings.pop("occupancy_objective")
    settings.pop("critical_region")
    path.write_text(json.dumps(metadata))
    assert evaluation_runs.load_saved_evaluation(destination)["reports"]["test"]
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, device="cpu", limit=1, seed=42, splits=("test",), evaluation_root=destination)
    settings["metrics_sha256"] = "invalid"
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.load_saved_evaluation(destination)


def test_reuse_requires_regional_metrics(inspectable_evaluation):
    destination, _, run = inspectable_evaluation
    report_path = destination / "test" / "report.json"
    report = json.loads(report_path.read_text())
    del report["target_metrics"]["all"]["occupancy_regions"]
    report_path.write_text(json.dumps(report))
    path = destination / "test" / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["report_sha256"] = evaluation_runs.file_hash(report_path)
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Incomplete"):
        evaluation_runs.evaluate_run(run, device="cpu", limit=1, seed=42, splits=("test",), evaluation_root=destination)



def test_direct_local_run_reuse_and_saved_inspection(inspectable_evaluation, monkeypatch, tmp_path):
    _, _, run = inspectable_evaluation
    calls = []

    def evaluate(checkpoint, root, *, split, output, limit, seed, global_geometry, **kwargs):
        assert not global_geometry
        calls.append(split)
        names = ["001", "002", "003"]
        indices = np.sort(np.random.default_rng(seed).choice(3, limit or 3, replace=False))
        ids = [names[int(index)] for index in indices]
        sides = {side: {
            "eligible": False,
            "central": False,
            "position": None,
            "integer_error": None,
            "exact": None,
        } for side in ("left", "top", "right", "bottom")}
        report = {
            "report_version": evaluation_runs.COMPACT_REPORT_VERSION,
            "local_policy": evaluation_runs.LOCAL_POLICY,
            "local_geometry_criteria": {"lattice_alignment": evaluation_runs.LOCAL_ALIGNMENT},
            "checkpoint": str(checkpoint),
            "dataset_root": str(root),
            "split": split,
            "subset_seed": seed,
            "subset_limit": limit,
            "sample_ids": ids,
            "records": [{"sample_id": name, "positive": False, "local_policy": evaluation_runs.LOCAL_POLICY, "local_boundaries": sides} for name in ids],
            "target_metrics": regional_metrics(),
            "geometry": {},
            "local_boundaries": {"all": {}, "central": {}, "by_direction": {}, "negative": {}},
        }
        output.write_text(json.dumps(report))
        return report

    monkeypatch.setattr(evaluation_runs, "evaluate", evaluate)
    destination = tmp_path / "local"
    kwargs = {
        "device": "cpu",
        "evaluation_root": destination,
        "splits": ("test",),
        "global_strategy": None,
    }
    first = evaluation_runs.evaluate_run(run, **kwargs)
    assert evaluation_runs.evaluate_run(run, **kwargs) == first
    assert calls == ["test"]
    saved = evaluation_runs.load_saved_evaluation(destination)
    assert saved["reports"] == first
    assert saved["settings"]["test"]["global_geometry"] is False
    assert saved["settings"]["test"]["global_strategy"] is None
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, **{**kwargs, "global_strategy": "d7.5"})
    assert calls == ["test"]


    # Historical dense local reports remain inspectable, not reusable as new
    # compact evaluations. Do not reinterpret their saved decisions.
    report_path = destination / "test" / "report.json"
    metadata_path = destination / "test" / "metadata.json"
    historical = json.loads(report_path.read_text())
    historical["report_version"] = evaluation_runs.REPORT_VERSION
    historical.pop("local_policy")
    historical["local_geometry_criteria"].pop("lattice_alignment")
    for record in historical["records"]:
        record.pop("local_policy")
    report_path.write_text(json.dumps(historical))
    metadata = json.loads(metadata_path.read_text())
    metadata["settings"]["evaluator_sha256"] = "312928b6615db2a4d236acbe94ac9381be4b8c95f0b7c942e15ac918d5a8c92f"
    metadata["settings"]["recognition_settings"].pop("local_policy")
    metadata["settings"]["recognition_settings"].pop("lattice_alignment")
    metadata["report_sha256"] = evaluation_runs.file_hash(report_path)
    metadata_path.write_text(json.dumps(metadata))
    assert evaluation_runs.load_saved_evaluation(destination)["reports"]["test"] == historical
    with pytest.raises(ValueError, match="incompatible"):
        evaluation_runs.evaluate_run(run, **kwargs)
    assert calls == ["test"]


def test_fresh_observations_can_follow_matching_global_report(evaluation_run, tmp_path, monkeypatch):
    from grid_geometry.evaluation import global_evaluate

    run, calls = evaluation_run
    run.training_dataset_identity = "training identity"
    destination = tmp_path / "combined"
    (destination / "global").mkdir(parents=True)
    settings = {
        "checkpoint": str(run.best_path),
        "checkpoint_sha256": evaluation_runs.file_hash(run.best_path),
        "dataset_root": str(run.dataset_root),
        "training_dataset_identity": run.training_dataset_identity,
    }
    monkeypatch.setattr(global_evaluate, "load_saved_global_evaluation", lambda root: {"settings": settings})
    settings["dataset_root"] = str(tmp_path / "different")
    with pytest.raises(ValueError, match="different inputs"):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, fresh=True)
    assert calls == []
    settings["dataset_root"] = str(run.dataset_root)
    evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, fresh=True)
    assert calls == ["val", "test"]
    assert (destination / "global").is_dir()
    with pytest.raises(FileExistsError):
        evaluation_runs.evaluate_run(run, device="cpu", evaluation_root=destination, fresh=True)
    assert calls == ["val", "test"]
