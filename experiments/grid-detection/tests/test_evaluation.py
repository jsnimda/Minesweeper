import json
from types import SimpleNamespace

import pytest

from grid_detection import evaluation


@pytest.fixture
def evaluation_run(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "EVALUATIONS_DIR", tmp_path / "evaluations")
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
        class Model:
            def add_callback(self, event, callback):
                assert event == 'on_val_end'
                self.callback = callback
            def val(self, **kwargs):
                self.callback(SimpleNamespace(dataloader=SimpleNamespace(dataset=SimpleNamespace(im_files=[])),
                              seen=0, class_map=list(range(1, len(evaluation.YOLO_CLASSES)+1)),
                              names=dict(enumerate(evaluation.YOLO_CLASSES)),
                              jdict=[], args=SimpleNamespace(save_json=True)))
                return metrics
        return Model()
    monkeypatch.setattr(evaluation, "YOLO", model)
    return run, calls


@pytest.mark.parametrize("state", ["empty", "partial", "complete", "incompatible"])
def test_existing_evaluation_destination_is_never_modified(evaluation_run, state):
    run, calls = evaluation_run
    root = evaluation.EVALUATIONS_DIR / "run_best_on_dataset"
    if state in ("complete", "incompatible"):
        evaluation.evaluate_run(run, device="cpu")
        if state == "incompatible":
            (root / "val" / "metadata.json").write_text('{}')
    else:
        root.mkdir(parents=True)
        if state == "partial":
            (root / "test").mkdir()
            (root / "test" / "report.json").write_text('partial')
    before = {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
              for path in root.rglob('*')}
    calls_before = len(calls)
    with pytest.raises(FileExistsError, match="already exists"):
        evaluation.evaluate_run(run, device="cpu")
    after = {str(path.relative_to(root)): path.read_bytes() if path.is_file() else None
             for path in root.rglob('*')}
    assert after == before
    assert len(calls) == calls_before


@pytest.mark.parametrize("damage", ["missing_metadata", "missing_report", "changed_report", "missing_field"])
def test_reject_incomplete_or_corrupt_report(evaluation_run, damage):
    run, calls = evaluation_run
    evaluation.evaluate_run(run, device="cpu")
    directory = evaluation.EVALUATIONS_DIR / "run_best_on_dataset" / "val"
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
        evaluation.load_saved_evaluation(run, evaluation.EVALUATIONS_DIR / "run_best_on_dataset")
    assert len(calls) == 2


def test_selected_checkpoint_settings_and_named_destination(evaluation_run, monkeypatch):
    run, calls = evaluation_run
    run.last_path = run.best_path.with_name("last.pt")
    run.last_path.write_bytes(b"last weights")
    options = []
    box = SimpleNamespace(ap_class_index=[], mp=.5, mr=.6, map50=.7, map75=.6, map=.5)
    metrics = SimpleNamespace(box=box, nt_per_class=[], nt_per_image=[], speed={})
    class Model:
        def __init__(self, path): calls.append(path)
        def add_callback(self, event, callback): self.callback = callback
        def val(self, **kwargs):
            options.append(kwargs)
            self.callback(SimpleNamespace(dataloader=SimpleNamespace(dataset=SimpleNamespace(im_files=[])),
                          seen=0, class_map=list(range(1, len(evaluation.YOLO_CLASSES)+1)),
                              names=dict(enumerate(evaluation.YOLO_CLASSES)),
                          jdict=[], args=SimpleNamespace(save_json=True)))
            return metrics
    monkeypatch.setattr(evaluation, "YOLO", Model)
    evaluation.evaluate_run(run, device="cpu", checkpoint="last", destination="alternate",
                            imgsz=320, batch=4, workers=2)
    assert calls == [str(run.last_path)] * 2
    assert all((o["imgsz"], o["batch"], o["workers"]) == (320, 4, 2) for o in options)
    assert (evaluation.EVALUATIONS_DIR / "alternate" / "val" / "report.json").is_file()
    assert not (evaluation.EVALUATIONS_DIR / "run_best_on_dataset" / "val").exists()
    with pytest.raises(FileExistsError, match="already exists"):
        evaluation.evaluate_run(run, device="cpu", checkpoint="best", destination="alternate")


@pytest.mark.parametrize("name", ["../outside", ""])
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


def test_test_only_evaluation_skips_empty_validation(evaluation_run):
    run, calls = evaluation_run
    run.dataset_config = {'train': 0, 'val': 0, 'test': 1}
    reports = evaluation.evaluate_run(run, device='cpu')
    assert list(reports) == ['test']
    assert len(calls) == 1
    assert not (evaluation.EVALUATIONS_DIR / 'run_best_on_dataset' / 'val').exists()
    with pytest.raises(FileExistsError, match='already exists'):
        evaluation.evaluate_run(run, device='cpu')
    assert len(calls) == 1


def test_evaluation_requires_an_available_split(evaluation_run):
    run, calls = evaluation_run
    run.dataset_config = {'train': 1, 'val': 0, 'test': 0}
    with pytest.raises(ValueError, match='no validation or test'):
        evaluation.evaluate_run(run, device='cpu')
    assert calls == []


def test_historical_reports_are_read_only_and_validated(evaluation_run):
    import shutil
    run, calls = evaluation_run
    reports = evaluation.evaluate_run(run, device="cpu")
    source = evaluation.EVALUATIONS_DIR / "run_best_on_dataset"
    legacy_root = run.directory / "evaluation"
    shutil.copytree(source, legacy_root)
    assert evaluation.evaluate_run(run, device="cpu", legacy=True) == reports
    assert len(calls) == 2
    (legacy_root / "val" / "report.json").write_text('{}')
    with pytest.raises(ValueError, match="incompatible"):
        evaluation.evaluate_run(run, device="cpu", legacy=True)
    assert len(calls) == 2


def test_missing_historical_report_does_not_create_directories(evaluation_run):
    run, calls = evaluation_run
    with pytest.raises(FileNotFoundError, match="historical"):
        evaluation.evaluate_run(run, device="cpu", legacy=True, legacy_name="old")
    assert not run.directory.exists()
    assert not calls


def test_evaluation_directory_is_independent_of_run(evaluation_run, tmp_path):
    run, calls = evaluation_run
    target = tmp_path / 'custom_evaluations'
    evaluation.evaluate_run(run, device='cpu', destination='val', evaluations_dir=target)
    assert (target / 'val' / 'test' / 'metadata.json').is_file()
    assert not run.directory.exists()
    assert len(calls) == 2


def test_prediction_identity_and_historical_report(evaluation_run):
    run, calls = evaluation_run
    run.records = []
    evaluation.evaluate_run(run, device='cpu')
    root = evaluation.EVALUATIONS_DIR / 'run_best_on_dataset'
    settings = evaluation.evaluation_settings(run)
    assert evaluation.load_evaluation_predictions(run, root, 'val', checkpoint='best', device='cpu',
                                                  settings=settings, confidence=.25) == {}
    path = root / 'val' / 'diagnostic_predictions.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='incompatible'):
        evaluation.load_evaluation_predictions(run, root, 'val', checkpoint='best', device='cpu',
                                               settings=settings, confidence=.25)
    assert len(calls) == 2


def test_historical_report_without_predictions_remains_readable(evaluation_run):
    run, calls = evaluation_run
    run.records = []
    reports = evaluation.evaluate_run(run, device='cpu')
    root = evaluation.EVALUATIONS_DIR / 'run_best_on_dataset'
    metadata_path = root / 'val' / 'metadata.json'
    metadata = json.loads(metadata_path.read_text())
    del metadata['predictions_sha256']
    metadata_path.write_text(json.dumps(metadata))
    (root / 'val' / 'diagnostic_predictions.json').unlink()
    import shutil
    shutil.copytree(root, run.directory / 'evaluation')
    assert evaluation.evaluate_run(run, device='cpu', legacy=True) == reports
    with pytest.raises(ValueError, match='no prediction export'):
        evaluation.load_evaluation_predictions(run, root, 'val', checkpoint='best', device='cpu',
                                               settings=evaluation.evaluation_settings(run), confidence=.25)
    assert len(calls) == 2


def test_saved_settings_and_overrides(evaluation_run):
    run, _ = evaluation_run
    assert evaluation.evaluation_settings(run) == {"imgsz": 640, "batch": 2, "workers": 0}
    assert evaluation.evaluation_settings(run, imgsz=320, batch=4, workers=3) == {
        "imgsz": 320, "batch": 4, "workers": 3}


@pytest.mark.parametrize("split", ["val", "test"])
def test_saved_inspection_uses_saved_environment(evaluation_run, monkeypatch, split):
    run, calls = evaluation_run
    run.records = []
    run.dataset_config = {"val": int(split == "val"), "test": int(split == "test")}
    reports = evaluation.evaluate_run(run, device="cpu")
    root = evaluation.EVALUATIONS_DIR / "run_best_on_dataset"
    monkeypatch.setattr(evaluation.ultralytics, "__version__", "different")
    saved = evaluation.load_saved_evaluation(run, root)
    assert saved.reports == reports
    assert saved.metadata[split]["settings"]["device"] == "cpu"
    assert evaluation.load_evaluation_predictions(run, root, split, saved=saved, confidence=.25) == {}
    with pytest.raises(FileExistsError, match="already exists"):
        evaluation.evaluate_run(run, device="another-device")
    assert len(calls) == 1


def test_missing_saved_evaluation_is_read_only(evaluation_run):
    run, calls = evaluation_run
    root = evaluation.EVALUATIONS_DIR / "missing"
    with pytest.raises(ValueError, match="Missing, incomplete"):
        evaluation.load_saved_evaluation(run, root)
    assert not root.exists()
    assert not calls


@pytest.mark.parametrize("damage", ["checkpoint", "dataset", "inventory", "report", "prediction", "missing_prediction"])
def test_saved_evaluation_rejects_changed_artifacts(evaluation_run, damage):
    run, calls = evaluation_run
    evaluation.evaluate_run(run, device="cpu")
    root = evaluation.EVALUATIONS_DIR / "run_best_on_dataset"
    if damage == "checkpoint":
        run.best_path.write_bytes(b"changed")
    elif damage == "dataset":
        (run.dataset_root / "manifest.jsonl").write_text("changed")
    elif damage == "inventory":
        (run.dataset_root / "images" / "val" / "new.png").write_bytes(b"image")
    elif damage == "report":
        (root / "val" / "report.json").write_text("{}")
    elif damage == "prediction":
        (root / "val" / "diagnostic_predictions.json").write_text("{}")
    else:
        (root / "val" / "diagnostic_predictions.json").unlink()
    with pytest.raises(ValueError, match="incomplete|corrupted|incompatible"):
        evaluation.load_saved_evaluation(run, root)
    assert len(calls) == 2


def test_saved_per_class_metrics_keep_order_and_missing_values():
    report = {'counts': {'instances_per_class': [0, 3]},
              'per_class': {'grid': {'precision': 0, 'recall': .5, 'ap50': .7}}}
    rows = evaluation.per_class_metrics(report)
    assert rows[0] == ('game_region', 0, None, None, None, None, None)
    assert rows[1] == ('grid', 3, 0, .5, .7, None, None)
    assert rows[2][1] is None


def test_saved_evaluation_performance_uses_wall_time():
    reports = {'val': {'counts': {'images': 10},
                       'timing_ms_per_image': {'preprocess': 1, 'inference': 2, 'postprocess': 3}},
               'test': {'counts': {'images': 0}, 'timing_ms_per_image': {}}}
    rows = evaluation.evaluation_performance(reports, {'val': {'validation_wall_seconds': 4},
                                                        'test': {'validation_wall_seconds': 0}})
    assert rows == [('val', 10, 1, 2, 3, 4, 2.5), ('test', 0, None, None, None, 0, None)]
