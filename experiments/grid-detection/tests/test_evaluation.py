import json
from types import SimpleNamespace

import pytest

from grid_detection import evaluation


@pytest.fixture
def evaluation_run(tmp_path, monkeypatch):
    root = tmp_path / "dataset"
    root.mkdir()
    for name in ("config.json", "manifest.jsonl", "data.yaml"):
        (root / name).write_text("dataset")
    for split in ("val", "test"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True)
    checkpoint = tmp_path / "best.pt"
    checkpoint.write_bytes(b"weights")
    run = SimpleNamespace(directory=tmp_path / "run", best_path=checkpoint,
                          dataset_root=root, data_yaml=root / "data.yaml",
                          args={"imgsz": 640, "batch": 2, "workers": 0})
    box = SimpleNamespace(ap_class_index=[], mp=.5, mr=.6, map50=.7, map75=.6, map=.5)
    metrics = SimpleNamespace(box=box, nt_per_class=[], nt_per_image=[], speed={"inference": 1})
    calls = []
    def model(path):
        calls.append(path)
        return SimpleNamespace(val=lambda **kwargs: metrics)
    monkeypatch.setattr(evaluation, "YOLO", model)
    return run, calls


def test_reuse_and_reject_changed_identity(evaluation_run):
    run, calls = evaluation_run
    first = evaluation.evaluate_run(run, device="cpu")
    assert len(calls) == 2
    assert evaluation.evaluate_run(run, device="cpu") == first
    assert len(calls) == 2
    run.best_path.write_bytes(b"different weights")
    with pytest.raises(ValueError, match="incompatible"):
        evaluation.evaluate_run(run, device="cpu")
    assert len(calls) == 2


@pytest.mark.parametrize("damage", ["missing_metadata", "missing_report", "changed_report", "missing_field"])
def test_reject_incomplete_or_corrupt_report(evaluation_run, damage):
    run, calls = evaluation_run
    evaluation.evaluate_run(run, device="cpu")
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
        del report["aggregate"]
        report_path.write_text(json.dumps(report))
        metadata_path = directory / "metadata.json"
        metadata = json.loads(metadata_path.read_text())
        metadata["report_sha256"] = evaluation.file_hash(report_path)
        metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="incomplete|Incomplete"):
        evaluation.evaluate_run(run, device="cpu")
    assert len(calls) == 2


def test_selected_checkpoint_settings_and_named_destination(evaluation_run, monkeypatch):
    run, calls = evaluation_run
    run.last_path = run.best_path.with_name("last.pt")
    run.last_path.write_bytes(b"last weights")
    options = []
    box = SimpleNamespace(ap_class_index=[], mp=.5, mr=.6, map50=.7, map75=.6, map=.5)
    metrics = SimpleNamespace(box=box, nt_per_class=[], nt_per_image=[], speed={})
    monkeypatch.setattr(evaluation, "YOLO", lambda path: (calls.append(path) or
                        SimpleNamespace(val=lambda **kwargs: (options.append(kwargs) or metrics))))
    evaluation.evaluate_run(run, device="cpu", checkpoint="last", destination="alternate",
                            imgsz=320, batch=4, workers=2)
    assert calls == [str(run.last_path)] * 2
    assert all((o["imgsz"], o["batch"], o["workers"]) == (320, 4, 2) for o in options)
    assert (run.directory / "evaluation" / "alternate" / "val" / "report.json").is_file()
    assert not (run.directory / "evaluation" / "val").exists()
    with pytest.raises(ValueError, match="incompatible"):
        evaluation.evaluate_run(run, device="cpu", checkpoint="best", destination="alternate")


@pytest.mark.parametrize("name", ["../outside", "val", "test", ""])
def test_invalid_destination_rejected(evaluation_run, name):
    run, _ = evaluation_run
    with pytest.raises(ValueError):
        evaluation.evaluate_run(run, device="cpu", destination=name)


def test_alternative_dataset_does_not_access_original(tmp_path, monkeypatch):
    directory = tmp_path / "runs" / "run"
    directory.mkdir(parents=True)
    original = tmp_path / "missing"
    alternative = tmp_path / "alternative"
    alternative.mkdir()
    (directory / "experiment.json").write_text(json.dumps({"dataset_path": str(original), "dataset_config": {"revision": 7, "classes": list(evaluation.YOLO_CLASSES)}}))
    (directory / "args.yaml").write_text("imgsz: 640\nbatch: 2\nworkers: 0\n")
    (alternative / "manifest.jsonl").write_text('{"split": "val"}\n')
    visited = []
    monkeypatch.setattr(evaluation, "validate_saved_dataset", lambda root: (visited.append(root) or {"revision": 8}))
    monkeypatch.setattr(evaluation, "validate_descriptor_path", lambda root: visited.append(root))
    run = evaluation.load_evaluation_run(tmp_path / "runs", "run", dataset_root=alternative)
    assert visited == [alternative.resolve(), alternative.resolve()]
    assert run.records == [{"split": "val"}]
    assert evaluation.evaluation_settings(run, batch=3) == {"imgsz": 640, "batch": 3, "workers": 0}
    with pytest.raises(ValueError, match="configuration differs"):
        evaluation.load_evaluation_run(tmp_path / "runs", "run")


def test_alternative_dataset_validation_failure_propagates(tmp_path, monkeypatch):
    directory = tmp_path / "run"
    directory.mkdir()
    (directory / "experiment.json").write_text(json.dumps({"dataset_path": "/missing", "dataset_config": {"classes": list(evaluation.YOLO_CLASSES)}}))
    (directory / "args.yaml").write_text("{}")
    def reject(root):
        raise ValueError("Unexpected data.yaml class order")
    monkeypatch.setattr(evaluation, "validate_saved_dataset", reject)
    with pytest.raises(ValueError, match="class order"):
        evaluation.load_evaluation_run(tmp_path, "run", dataset_root=tmp_path / "other")
