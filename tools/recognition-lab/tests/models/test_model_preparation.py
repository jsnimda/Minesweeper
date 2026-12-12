from pathlib import Path
from types import SimpleNamespace

import pytest

from recognition_lab.models.configuration import MODEL_KEYS, load_configured
from recognition_lab.models.identity import ModelIdentity, fingerprint_before_load
from recognition_lab.recognition.pipeline import Pipeline, Settings


@pytest.mark.parametrize('adaptive', [False, True])
def test_cell_bucket_preparation_lifecycle(tmp_path, monkeypatch, adaptive):
    import torch
    from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
    from cell_recognition.encoder_batch import EncoderBatchPolicy, ENCODER_BATCH_BUCKETS
    from cell_recognition.incremental import IncrementalBoardSession
    from cell_recognition.models import ModelSpec, create_model
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE

    spec = ModelSpec(architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE) if adaptive else ModelSpec()
    path = tmp_path / 'cell.pt'
    path.write_bytes(b'fixture')
    digest, _, status = fingerprint_before_load(path)
    pipeline = Pipeline(cell_batch_policy=EncoderBatchPolicy())
    model = create_model(spec).train()
    pipeline.cell = LoadedModel(model, spec, {'extraction_implementation': TORCH_EXTRACTOR,
                                'preprocessing': {'extraction_method': 'hybrid', 'min_size': 10, 'max_size': 24}})
    pipeline.cell_path, pipeline.cell_id = path, 7
    pipeline.cell_requested_device = 'cpu'
    pipeline.cell_identity = ModelIdentity(digest, status)
    calls = []

    def record(module, args):
        batch, = args
        assert not module.training and torch.is_inference_mode_enabled()
        assert batch.device.type == 'cpu' and batch.dtype == torch.float32 and batch.is_contiguous()
        calls.append(tuple(batch.shape))

    def prepare(enabled=True):
        outcome, = load_configured(pipeline, [('cell', path, 'cpu')], lambda *args: None,
                                   settings=Settings(device='cpu'), warm_up=enabled)
        assert outcome.load == 'reused' and not outcome.changed
        return outcome

    monkeypatch.setattr(IncrementalBoardSession, '__init__', lambda *args: pytest.fail('warm-up created a session'))
    hook = model.encoder.register_forward_pre_hook(record)
    assert prepare(False).preparation == 'disabled' and not calls
    first = prepare()
    assert first.preparation == 'prepared' and 'encoder buckets' in first.detail and 'ms included' in first.detail
    size = 17 if adaptive else 32
    full = (480, 3, 32, 32)
    assert calls == [full] + [(n, 3, size, size) for n in ENCODER_BATCH_BUCKETS]
    calls.clear()
    assert prepare().preparation == 'reused' and not calls
    pipeline.cell_batch_policy = EncoderBatchPolicy(buckets=(5,))
    assert prepare().preparation == 'prepared' and calls == [full, (5, 3, size, size)]
    calls.clear()
    pipeline.cell_batch_policy = EncoderBatchPolicy('native')
    assert prepare().preparation == 'prepared' and calls == [full]
    pipeline.cell_batch_policy = None  # CPU default has the same effective policy.
    assert prepare().preparation == 'reused' and calls == [full]
    hook.remove()

    def fail_bucket(module, args):
        if len(args[0]) == 5:
            raise RuntimeError('bucket failed')

    hook = model.encoder.register_forward_pre_hook(fail_bucket)
    pipeline.cell_batch_policy = EncoderBatchPolicy(buckets=(5,))
    failed = prepare()
    assert failed.preparation == 'failed' and failed.available and 'bucket failed' in failed.error
    assert pipeline.preparation.signature('cell') is None
    hook.remove()
    assert prepare().preparation == 'prepared' and pipeline.preparation.failure('cell') is None


def test_preparation_preference_default_and_restore(app):
    from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog

    dialog = PreferencesDialog(DEFAULTS)
    assert dialog.warm_up_models.isChecked()
    dialog.warm_up_models.setChecked(False)
    dialog.restore_defaults()
    assert dialog.values()['warm_up_models'] is True
    dialog.close()


def test_reuse_invalidation_and_failure_isolation(tmp_path, monkeypatch):
    from recognition_lab.models import preparation as model_preparation
    pipeline = Pipeline()
    paths = []
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        path = tmp_path / key
        path.write_bytes(key.encode())
        paths.append((key, path, 'cpu'))
        def load(filename, device=None, key=key):
            path = Path(filename)
            digest, _, status = fingerprint_before_load(path)
            setattr(pipeline, key, object())
            setattr(pipeline, key + '_path', path)
            setattr(pipeline, key + '_identity', ModelIdentity(digest, status))
            setattr(pipeline, key + '_id', object())
            if key in ('cell', 'numeric'):
                setattr(pipeline, key + '_requested_device', device)
        setattr(pipeline, 'load_' + key, load)
    calls = []
    def warm(pipeline, key, settings, progress):
        calls.append(key)
        if key == 'phase':
            raise ValueError('warm failure')
        return 'cpu', 'fixture', None, 1.0
    monkeypatch.setattr(model_preparation, 'warm_model', warm)
    monkeypatch.setattr(model_preparation, 'still_on_device', lambda *args: True)
    settings = Settings(device='cpu')
    progress = []
    outcomes = load_configured(pipeline, paths, lambda *x: progress.append(x), settings=settings, warm_up=True)
    assert calls == ['yolo', 'phase', 'cell', 'numeric']
    assert 'warm-up failed' in outcomes[1][2] and pipeline.phase is not None
    assert 'warm-up 1.000 ms' in outcomes[0][2]
    failure = pipeline.preparation.failure('phase')
    assert failure is not None and 'warm failure' in failure.error
    pipeline.preparation.clear_signature('phase')
    assert pipeline.preparation.failure('phase') is failure
    signature = pipeline.preparation.signature('yolo')
    pipeline.preparation.clear_failure('yolo')
    assert signature is not None and pipeline.preparation.signature('yolo') == signature
    assert progress[-1][0] == 'total'
    calls.clear()
    load_configured(pipeline, [paths[0], paths[2]], lambda *x: None, settings=settings, warm_up=True)
    assert calls == []
    load_configured(pipeline, [paths[0], paths[2]], lambda *x: None,
                    settings=Settings(device='cpu', imgsz=640), warm_up=True)
    assert calls == ['yolo']
    pipeline.preparation.clear_signature('numeric')
    calls.clear()
    result = load_configured(pipeline, [paths[3]], lambda *x: None, settings=settings, warm_up=True)
    assert result[0][1] == 'reused' and calls == ['numeric']


def test_warm_model_workloads_and_inference_mode(monkeypatch):
    import numpy as np
    import torch
    from recognition_lab.models import preparation as prep
    from grid_geometry.recognition import predictor as geometry_predictor
    from cell_recognition import inference as cell_inference
    from numeric_recognition import inference as numeric_inference

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.input_size = (24, 16)
    class Detector:
        def __init__(self):
            self.model = Net()
            self.predictor = SimpleNamespace(model=SimpleNamespace(device=torch.device('cpu')))
        def predict(self, **kwargs):
            assert torch.is_inference_mode_enabled() and not self.model.training
            assert kwargs['source'].size == (2940, 1912)
            assert (kwargs['imgsz'], kwargs['conf'], kwargs['device'], kwargs['verbose']) == (640, .4, 'cpu', False)
    batches = []
    class Predictor:
        def __init__(self, model, device, batch_size):
            assert not model.training and device == 'cpu' and batch_size == 3
        def __call__(self, images, masks):
            assert torch.is_inference_mode_enabled()
            assert all(x.shape == (16, 24, 3) and x.dtype == np.uint8 for x in images)
            assert all(x.shape == (16, 24) and x.dtype == np.bool_ and x.all() for x in masks)
            batches.append(len(images))
    cells = []
    def board(loaded, image, x, y):
        assert torch.is_inference_mode_enabled() and not loaded.model.training
        assert image.shape == (512, 960, 3)
        assert len(x) == 31 and len(y) == 17
        assert (np.diff(x) > 0).all() and (np.diff(y) > 0).all()
        assert x[-1] == image.shape[1] and y[-1] == image.shape[0]
        cells.append(480)
    crops = []
    def numeric(loaded, image):
        assert torch.is_inference_mode_enabled() and not loaded.model.training
        assert image.mode == 'RGB'
        crops.append(image.size)
    monkeypatch.setattr(geometry_predictor, 'ModelPredictor', Predictor)
    monkeypatch.setattr(cell_inference, 'recognize_board', board)
    monkeypatch.setattr(numeric_inference, 'recognize_numeric', numeric)
    pipeline = Pipeline()
    pipeline.yolo = Detector()
    pipeline.phase = Net()
    pipeline.cell = SimpleNamespace(model=Net())
    pipeline.numeric = SimpleNamespace(model=Net())
    settings = Settings(device='cpu', imgsz=640, confidence=.4, batch_size=3)
    events = []
    for key in ('yolo', 'phase', 'cell', 'numeric'):
        device, shapes, _, elapsed = prep.warm_model(pipeline, key, settings, lambda *event: events.append(event))
        assert device == 'cpu' and shapes and elapsed >= 0
    assert batches == [1, 3] and cells == [480]
    assert crops == [(32, 16), (48, 24), (64, 32)]
    assert any('Preparing geometry device' in event[1] for event in events)


def test_synchronization_dispatch_and_failure(monkeypatch):
    import torch
    from recognition_lab.models import preparation as prep
    calls = []
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: calls.append('cuda'))
    monkeypatch.setattr(torch.mps, 'synchronize', lambda: calls.append('mps'))
    for device in ('cpu', 'cuda', 'mps'): prep.synchronize(device)
    assert calls == ['cuda', 'mps']
    def fail(): raise RuntimeError('sync failed')
    monkeypatch.setattr(torch.mps, 'synchronize', fail)
    with pytest.raises(RuntimeError, match='sync failed'): prep.synchronize('mps')


def test_geometry_device_recovery_and_unavailability(monkeypatch):
    import torch
    from recognition_lab.models import preparation as prep
    class Net(torch.nn.Module):
        def __init__(self, recovery_fails):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
            self.calls = 0
            self.recovery_fails = recovery_fails
        def to(self, device):
            self.calls += 1
            if self.calls == 1 or self.recovery_fails: raise RuntimeError('transfer failed')
            return self
    for recovery_fails in (False, True):
        pipeline = Pipeline()
        model = pipeline.phase = Net(recovery_fails)
        pipeline.phase_id = 1
        with pytest.raises(RuntimeError, match='transfer failed'):
            prep.warm_model(pipeline, 'phase', Settings(device='cpu'), lambda *args: None)
        assert pipeline.phase is (None if recovery_fails else model)
        assert model.calls == 2


def test_actual_device_mismatch_does_not_prepare(monkeypatch):
    import torch
    from recognition_lab.models import preparation as prep
    pipeline = Pipeline()
    pipeline.yolo = SimpleNamespace(model=torch.nn.Linear(1, 1),
                                    predictor=SimpleNamespace(model=SimpleNamespace(device='mps')),
                                    predict=lambda **kwargs: None)
    with pytest.raises(RuntimeError, match='actual execution device'):
        prep.warm_model(pipeline, 'yolo', Settings(device='cpu'), lambda *args: None)


@pytest.mark.usefixtures('isolate_window_project_root')
def test_bulk_availability_change_invalidation_and_status(app, tmp_path, monkeypatch):
    from recognition_lab.app import main_window as ui
    from recognition_lab.models import preparation as prep
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    path = tmp_path / 'phase.pt'
    path.write_bytes(b'phase')
    window = ui.MainWindow()
    try:
        for key in ('yolo', 'cell', 'numeric'):
            window.model_controls.checkpoint_field(key).clear()
        window.model_controls.phase_path.setText(str(path))
        digest, _, status = fingerprint_before_load(path)
        window.pipeline.phase = object()
        window.pipeline.phase_path = path
        window.pipeline.phase_id = 42
        window.pipeline.phase_identity = ModelIdentity(digest, status)
        cleared = []
        monkeypatch.setattr(window.session.selection, 'clear_dense', lambda: cleared.append('dense'))
        monkeypatch.setattr(window.recognition_controller, 'invalidate_cells', lambda: cleared.append('cell'))
        monkeypatch.setattr(window.operations, 'start_with_progress',
                            lambda action, done, **kw: done(action(lambda *args: None)))
        def fail(pipeline, key, settings, progress):
            pipeline.unload_phase()
            raise RuntimeError('recovery failed')
        monkeypatch.setattr(prep, 'warm_model', fail)
        window.lifecycle_controller.load_all_models()
        assert cleared == ['dense', 'cell']
        assert window.pipeline.phase is None
        assert '1 warm-up failed' in window.lifecycle_controller.preparation_summary
        assert '3 unconfigured' in window.lifecycle_controller.preparation_summary
        assert len(window.lifecycle_controller.preparation_summary) < 100
        assert 'model unavailable' in window.session_log.text()
    finally:
        window.close(); app.processEvents()


@pytest.mark.usefixtures('isolate_window_project_root')
def test_failed_warm_preserves_unchanged_results_and_panel_status(app, tmp_path, monkeypatch):
    from recognition_lab.app import main_window as ui
    from recognition_lab.models import preparation as prep
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    path = tmp_path / 'yolo.pt'; path.write_bytes(b'checkpoint')
    window = ui.MainWindow()
    try:
        for key in ('phase', 'cell', 'numeric'): window.model_controls.checkpoint_field(key).clear()
        window.model_controls.yolo_path.setText(str(path))
        digest, _, status = fingerprint_before_load(path)
        window.pipeline.yolo = object()
        window.pipeline.yolo_path = path
        window.pipeline.yolo_id = 1
        window.pipeline.yolo_identity = ModelIdentity(digest, status)
        sentinel = object()
        window.session.selection.numeric_results[0] = sentinel
        def fail(*args): raise ValueError('fixture failure')
        monkeypatch.setattr(prep, 'warm_model', fail)
        monkeypatch.setattr(window.operations, 'start_with_progress',
                            lambda action, done, **kw: done(action(lambda *args: None)))
        window.lifecycle_controller.load_all_models()
        assert window.session.selection.numeric_results[0] is sentinel
        assert 'Preparation: Failed' in window.model_controls.loaded.text()
        assert 'warm-up failed' in window.lifecycle_controller.preparation_summary
        window.model_controls.imgsz.setValue(640)
        assert 'Preparation: Loaded, not prepared' in window.model_controls.loaded.text()
        assert window.pipeline.preparation.failure('yolo') is None
        assert 'fixture failure' in window.session_log.text()
    finally:
        window.close(); app.processEvents()


@pytest.mark.usefixtures('isolate_window_project_root')
def test_individual_loading_warm_preference(app, tmp_path, monkeypatch):
    from recognition_lab.app import main_window as ui
    from recognition_lab.models import preparation as prep
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    path = tmp_path / 'yolo.pt'; path.write_bytes(b'checkpoint')
    window = ui.MainWindow()
    try:
        window.model_controls.yolo_path.setText(str(path))
        calls = []
        def loader(filename):
            digest, _, status = fingerprint_before_load(Path(filename))
            window.pipeline.yolo = object(); window.pipeline.yolo_path = Path(filename)
            window.pipeline.yolo_id = len(calls) + 1
            window.pipeline.yolo_identity = ModelIdentity(digest, status)
        monkeypatch.setattr(window.pipeline, 'load_yolo', loader)
        monkeypatch.setattr(prep, 'warm_model', lambda *args: (calls.append('warm') or ('cpu', 'fixture', None, 1.0)))
        monkeypatch.setattr(prep, 'still_on_device', lambda *args: True)
        monkeypatch.setattr(window.operations, 'start_with_progress',
                            lambda action, done, **kw: done(action(lambda *args: None)))
        window.preferences_controller.values['warm_up_models'] = False
        window.lifecycle_controller.model_action('yolo', True)
        assert calls == [] and 'warm-up disabled' in window.lifecycle_controller.preparation_summary
        window.preferences_controller.values['warm_up_models'] = True
        window.lifecycle_controller.model_action('yolo', True)
        assert calls == ['warm'] and '1/1 model(s) prepared' in window.lifecycle_controller.preparation_summary
        assert 'Prepared for representative inputs' in window.model_controls.loaded.text()
    finally:
        window.close(); app.processEvents()


def test_warm_sync_failure_does_not_mark_prepared(tmp_path, monkeypatch):
    import torch
    from recognition_lab.models import preparation as prep
    path = tmp_path / 'yolo'; path.write_bytes(b'checkpoint')
    pipeline = Pipeline()
    digest, _, status = fingerprint_before_load(path)
    pipeline.yolo = SimpleNamespace(model=torch.nn.Linear(1, 1),
                                    predictor=SimpleNamespace(model=SimpleNamespace(device='cpu')),
                                    predict=lambda **kwargs: None)
    pipeline.yolo_id = 1; pipeline.yolo_path = path
    pipeline.yolo_identity = ModelIdentity(digest, status)
    def fail(device): raise RuntimeError('sync failure')
    monkeypatch.setattr(prep, 'synchronize', fail)
    outcome = load_configured(pipeline, [('yolo', path, 'cpu')], lambda *a: None,
                              settings=Settings(device='cpu'), warm_up=True)[0]
    assert outcome.load == 'reused' and outcome.preparation == 'failed' and outcome.available
    assert not outcome.changed and all(pipeline.preparation.signature(key) is None for key in MODEL_KEYS)
    assert 'sync failure' in outcome.error


def test_preparation_summary_counts():
    from recognition_lab.models.configuration import PreparationOutcome, summary
    def outcome(load, preparation, available=True):
        return PreparationOutcome('yolo', load, preparation, available, False)
    assert '2 prepared model(s) reused' in summary([outcome('reused', 'reused')] * 2)
    assert 'warm-up disabled' in summary([outcome('loaded', 'disabled')])
    value = summary([outcome('failed', 'not attempted', False), outcome('reused', 'failed')], 2)
    assert '1 load failed' in value and '1 warm-up failed' in value and '2 unconfigured' in value


def test_cell_workload_real_board_extraction(monkeypatch):
    import torch
    from cell_recognition import inference
    from cell_recognition.models.architecture import INDEPENDENT_ARCHITECTURE
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.models.preparation import warm_model
    class CellNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(()))
        def forward(self, inputs):
            assert inputs.shape == (480, 3, 32, 32)
            return torch.zeros((480, len(VISIBLE_CLASSES)), device=inputs.device) + self.weight
    pipeline = Pipeline()
    pipeline.cell = SimpleNamespace(model=CellNet(), metadata={},
                                    spec=SimpleNamespace(architecture=INDEPENDENT_ARCHITECTURE, is_adaptive=False))
    original = inference.recognize_board
    seen = []
    def capture(*args):
        result = original(*args)
        seen.append(result.extraction_valid)
        return result
    monkeypatch.setattr(inference, 'recognize_board', capture)
    warm_model(pipeline, 'cell', Settings(device='cpu'), lambda *args: None)
    assert seen[0].shape == (16, 30) and seen[0].all()


def test_detection_failed_rebuild_restores_previous_predictor(monkeypatch):
    import torch
    from recognition_lab.models.preparation import warm_model
    old = object()
    class Detector:
        model = torch.nn.Linear(1, 1)
        predictor = old
        def predict(self, **kwargs):
            self.predictor = object()
            raise RuntimeError('prediction failed')
    pipeline = Pipeline(); pipeline.yolo = Detector()
    with pytest.raises(RuntimeError, match='prediction failed'):
        warm_model(pipeline, 'yolo', Settings(device='cpu'), lambda *args: None)
    assert pipeline.yolo.predictor is old


def test_warm_preference_persistence_and_cancel(widget_parent, tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtWidgets import QApplication, QToolBar
    from recognition_lab.app.preferences import PreferencesDialog
    from recognition_lab.app.preferences_controller import PreferencesController

    def restore():
        settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
        toolbar = QToolBar(widget_parent)
        return PreferencesController(settings, widget_parent, QApplication.style().objectName(),
                                     toolbar.setToolButtonStyle, lambda: None)

    def accept(dialog):
        dialog.warm_up_models.setChecked(False)
        dialog.accept()
        return dialog.result()

    def cancel(dialog):
        dialog.warm_up_models.setChecked(True)
        dialog.reject()
        return dialog.result()

    controller = restore()
    monkeypatch.setattr(PreferencesDialog, 'exec', accept)
    controller.edit_preferences()
    controller.settings.sync()
    assert controller.settings.value('preferences/warm_up_models', type=bool) is False
    monkeypatch.setattr(PreferencesDialog, 'exec', cancel)
    controller.edit_preferences()
    assert controller.values['warm_up_models'] is False
    restored = restore()
    assert restored.values['warm_up_models'] is False
    assert restored.warm_up_models() is False


@pytest.mark.usefixtures('isolate_window_project_root')
def test_device_resolution_failure_retained_until_relevant_settings_change(app, tmp_path, monkeypatch):
    from recognition_lab.app import main_window as ui
    from recognition_lab.models import preparation as prep
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    path = tmp_path / 'yolo.pt'; path.write_bytes(b'checkpoint')
    window = ui.MainWindow()
    try:
        for key in ('phase', 'cell', 'numeric'): window.model_controls.checkpoint_field(key).clear()
        window.model_controls.yolo_path.setText(str(path))
        window.model_controls.device.setCurrentText('cuda')
        digest, _, status = fingerprint_before_load(path)
        model = window.pipeline.yolo = object()
        window.pipeline.yolo_path = path
        window.pipeline.yolo_id = 1
        window.pipeline.yolo_identity = ModelIdentity(digest, status)
        sentinel = object()
        window.session.selection.numeric_results[0] = sentinel
        def resolve(device):
            if device == 'cuda': raise RuntimeError('cuda unavailable')
            return device
        monkeypatch.setattr(prep, 'device_for', resolve)
        monkeypatch.setattr(window.operations, 'start_with_progress',
                            lambda action, done, **kw: done(action(lambda *args: None)))
        window.lifecycle_controller.load_all_models()
        failure = window.pipeline.preparation.failure('yolo')
        assert failure.signature is None and 'cuda unavailable' in failure.error
        assert 'Preparation: Failed — RuntimeError: cuda unavailable' in window.model_controls.loaded.text()
        assert window.pipeline.yolo is model and window.session.selection.numeric_results[0] is sentinel
        assert window.pipeline.preparation.signature('yolo') is None
        window.model_controls.padding.setValue(1)
        assert window.pipeline.preparation.failure('yolo') == failure
        window.model_controls.imgsz.setValue(640)
        assert window.pipeline.preparation.failure('yolo') is None
        assert 'Preparation: Loaded, not prepared' in window.model_controls.loaded.text()
        assert 'cuda unavailable' in window.session_log.text()
    finally:
        window.close(); app.processEvents()
