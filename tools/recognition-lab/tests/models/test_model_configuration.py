import pytest
from pathlib import Path

from PySide6.QtWidgets import QApplication

from recognition_lab.app import main_window as ui
from recognition_lab.models.configuration import checkpoint_path, load_configured, stored_path
from recognition_lab.models.identity import ModelIdentity, fingerprint_before_load
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.results import Detection, RecognitionResult


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_paths_are_portable_and_missing_paths_are_preserved(tmp_path, monkeypatch):
    project = tmp_path / 'project'
    project.mkdir()
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert checkpoint_path('missing.pt', project) == project / 'models/missing.pt'
    assert stored_path(str(project / 'models/missing.pt'), project) == 'missing.pt'
    assert stored_path(str(elsewhere / 'external.pt'), project) == str(elsewhere / 'external.pt')
    assert checkpoint_path('nested/checkpoint.pt', project) == project / 'models/nested/checkpoint.pt'
    assert stored_path(str(project / 'models/nested/checkpoint.pt'), project) == 'nested/checkpoint.pt'
    assert stored_path(str(project / 'elsewhere.pt'), project) == str(project / 'elsewhere.pt')
    assert stored_path('../elsewhere.pt', project) == str(project / 'elsewhere.pt')
    assert stored_path('', project) == ''
    assert checkpoint_path('', project) is None


def test_configuration_persists_without_loading(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    project = tmp_path / 'project'
    monkeypatch.setattr(ui, 'PROJECT_ROOT', project)
    window = ui.MainWindow()
    defaults = (window.model_controls.device.currentText(), window.model_controls.imgsz.value(), window.model_controls.conf.value(),
                window.model_controls.padding.value(), window.model_controls.batch_size.value())
    assert defaults == ('auto', 1280, .25, 0, 8)
    external = tmp_path / 'external.pt'
    paths = [project / 'models/a.pt', project / 'models/b.pt', external, project / 'models/d.pt']
    for key, path in zip(('yolo', 'phase', 'cell', 'numeric'), paths):
        window.model_controls.checkpoint_field(key).setText(str(path))
    window.model_controls.device.setCurrentText('cpu')
    window.model_controls.imgsz.setValue(640); window.model_controls.conf.setValue(.4)
    window.model_controls.padding.setValue(12); window.model_controls.batch_size.setValue(4)
    assert window.app_settings.value('models/yolo/path') == 'a.pt'
    assert window.app_settings.value('models/cell/path') == str(external)
    window.close(); app.processEvents()
    other = tmp_path / 'cwd'; other.mkdir(); monkeypatch.chdir(other)
    restored = ui.MainWindow()
    try:
        assert [restored.model_controls.checkpoint_field(key).text() for key in ('yolo', 'phase', 'cell', 'numeric')] == ['a.pt', 'b.pt', str(external), 'd.pt']
        assert (restored.model_controls.device.currentText(), restored.model_controls.imgsz.value(), restored.model_controls.conf.value(),
                restored.model_controls.padding.value(), restored.model_controls.batch_size.value()) == ('cpu', 640, .4, 12, 4)
        assert all(getattr(restored.pipeline, key) is None for key in ('yolo', 'phase', 'cell', 'numeric'))
        assert 'Configured, not loaded' in restored.model_controls.loaded.text()
    finally:
        restored.close(); app.processEvents()


def test_bulk_loading_reuse_changed_file_device_and_failure(tmp_path):
    pipeline = Pipeline()
    first = tmp_path / 'one.pt'; first.write_bytes(b'one')
    second = tmp_path / 'two.pt'; second.write_bytes(b'two')
    missing = tmp_path / 'missing.pt'
    calls = []
    def loader(key):
        def load(path, device=None):
            path = Path(path)
            calls.append((key, path, device))
            if not path.is_file(): raise FileNotFoundError(path)
            digest, _, status = fingerprint_before_load(path)
            setattr(pipeline, key, object()); setattr(pipeline, key + '_path', path)
            setattr(pipeline, key + '_identity', ModelIdentity(digest, status))
            setattr(pipeline, key + '_id', len(calls))
            if key in ('cell', 'numeric'): setattr(pipeline, key + '_requested_device', device)
        return load
    pipeline.load_yolo = loader('yolo'); pipeline.load_cell = loader('cell'); pipeline.load_numeric = loader('numeric')
    config = [('yolo', first, 'cpu'), ('phase', None, 'cpu'), ('cell', second, 'cpu'), ('numeric', missing, 'cpu')]
    progress = []
    outcomes = load_configured(pipeline, config, lambda *event: progress.append(event))
    assert [item[1] for item in outcomes] == ['loaded', 'loaded', 'failed']
    assert len(progress) == 6
    old_cell = pipeline.cell
    assert [x[1] for x in load_configured(pipeline, config, lambda *a: None)] == ['reused', 'reused', 'failed']
    first.write_bytes(b'changed')
    changed = [('yolo', first, 'cuda'), ('cell', second, 'cuda')]
    assert [x[1] for x in load_configured(pipeline, changed, lambda *a: None)] == ['loaded', 'loaded']
    assert pipeline.cell is not old_cell
    current = pipeline.cell
    failure = load_configured(pipeline, [('cell', missing, 'cpu')], lambda *a: None)
    assert failure[0][1] == 'failed' and pipeline.cell is current


def test_bulk_ui_preserves_configuration_and_invalidates_only_replaced_models(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    path = tmp_path / 'model.pt'; path.write_bytes(b'model')
    for key in ('phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).clear()
    window.model_controls.yolo_path.setText(str(path))
    calls = []
    def load_yolo(filename):
        calls.append(filename)
        digest, _, status = fingerprint_before_load(Path(filename))
        window.pipeline.yolo = object()
        window.pipeline.yolo_path = Path(filename)
        window.pipeline.yolo_id = len(calls)
        window.pipeline.yolo_identity = ModelIdentity(digest, status)
    monkeypatch.setattr(window.pipeline, 'load_yolo', load_yolo)
    def start(action, done, **kwargs):
        done(action(lambda *args: None))
    monkeypatch.setattr(window.operations, 'start_with_progress', start)
    try:
        window.session.selection.numeric_results[0] = object()
        window.lifecycle_controller.load_all_models()
        assert len(calls) == 1 and not window.session.selection.numeric_results
        assert 'Configured checkpoint loaded' in window.model_controls.loaded.text()
        window.session.selection.numeric_results[0] = object()
        window.lifecycle_controller.load_all_models()
        assert len(calls) == 1 and window.session.selection.numeric_results
        window.session.selection.replace(RecognitionResult([Detection('grid', .9, (0, 0, 10, 10))]))
        window.lifecycle_controller.unload_all_models()
        assert window.pipeline.yolo is None and not window.session.selection.numeric_results
        assert window.session.result is None
        assert window.model_controls.yolo_path.text() == str(path)
        assert window.app_settings.value('models/yolo/path') == str(path)
        assert 'Configured, not loaded' in window.model_controls.loaded.text()
    finally:
        window.close(); app.processEvents()


def test_bulk_uses_worker_and_disables_conflicting_operations(monkeypatch, tmp_path):
    from PySide6.QtCore import QEventLoop, QTimer
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    path = tmp_path / 'checkpoint.pt'; path.write_bytes(b'checkpoint')
    window.model_controls.yolo_path.setText(str(path))
    for key in ('phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).clear()
    def load(filename):
        digest, _, status = fingerprint_before_load(Path(filename))
        window.pipeline.yolo = object()
        window.pipeline.yolo_path = Path(filename)
        window.pipeline.yolo_id = 1
        window.pipeline.yolo_identity = ModelIdentity(digest, status)
    monkeypatch.setattr(window.pipeline, 'load_yolo', load)
    try:
        loop = QEventLoop()
        window.operations.finished.connect(loop.quit)
        window.lifecycle_controller.load_all_models()
        assert window.operations.worker is not None
        assert not window.actions['load_yolo'].isEnabled()
        assert not window.actions['load_all_models'].isEnabled()
        assert not window.model_controls.yolo_path.isEnabled()
        QTimer.singleShot(5000, loop.quit)
        loop.exec()
        app.processEvents()
        assert window.operations.worker is None and window.pipeline.yolo_id == 1
        assert window.model_controls.yolo_path.isEnabled()
    finally:
        window.close(); app.processEvents()


def test_failure_status_tracks_configuration_and_unload(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    previous = object()
    window.pipeline.yolo = previous
    window.pipeline.yolo_path = tmp_path / 'old.pt'
    window.pipeline.yolo_id = 7
    window.pipeline.yolo_identity = ModelIdentity('abc', 'available')
    for key in ('phase', 'cell', 'numeric'):
        window.model_controls.checkpoint_field(key).clear()
    window.model_controls.yolo_path.setText('missing.pt')
    def start(action, done, **kwargs):
        done(action(lambda *args: None))
    monkeypatch.setattr(window.operations, 'start_with_progress', start)
    try:
        window.lifecycle_controller.load_all_models()
        assert window.pipeline.yolo is previous
        assert 'Loading failed:' in window.model_controls.loaded.text()
        log = window.session_log.text()
        assert 'yolo: failed' in log
        window.model_controls.conf.setValue(.5)
        window.model_controls.device.setCurrentText('cpu')
        assert 'yolo' in window.lifecycle_controller.failures
        window.model_controls.yolo_path.setText('another.pt')
        assert 'yolo' not in window.lifecycle_controller.failures
        assert 'Configuration changed since loading' in window.model_controls.loaded.text()
        assert window.pipeline.yolo is previous
        assert log in window.session_log.text()
        window.lifecycle_controller.failures.update(yolo='failure', phase='other failure')
        window.lifecycle_controller.model_action('yolo', False)
        assert 'yolo' not in window.lifecycle_controller.failures
        assert window.lifecycle_controller.failures['phase'] == 'other failure'
        assert log in window.session_log.text()
    finally:
        window.close(); app.processEvents()


def test_failure_status_clears_only_for_relevant_changes(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    try:
        window.lifecycle_controller.failures.update({key: key + ' failure' for key in ('yolo', 'phase', 'cell', 'numeric')})
        window.model_controls.padding.setValue(3)
        assert set(window.lifecycle_controller.failures) == {'yolo', 'phase', 'cell', 'numeric'}
        window.model_controls.cell_path.setText('other.pt')
        assert set(window.lifecycle_controller.failures) == {'yolo', 'phase', 'numeric'}
        window.model_controls.device.setCurrentText('cpu')
        assert set(window.lifecycle_controller.failures) == {'yolo', 'phase'}
        window.model_controls.phase_path.setText('other-phase.pt')
        assert set(window.lifecycle_controller.failures) == {'yolo'}
    finally:
        window.close(); app.processEvents()


def test_pending_summary_resolves_relative_paths_from_models_directory(monkeypatch, tmp_path):
    from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
    app = QApplication.instance() or QApplication([])
    project = tmp_path / 'project'
    elsewhere = tmp_path / 'elsewhere'; elsewhere.mkdir()
    monkeypatch.setattr(ui, 'PROJECT_ROOT', project)
    monkeypatch.chdir(elsewhere)
    window = ui.MainWindow()
    try:
        yolo = project / 'models' / 'det.pt'
        phase = project / 'models' / 'geo.pt'
        window.model_controls.yolo_path.setText('det.pt')
        window.model_controls.phase_path.setText('geo.pt')
        window.pipeline.yolo_path, window.pipeline.yolo_id = yolo, 1
        window.pipeline.phase_path, window.pipeline.phase_id = phase, 2
        result = RecognitionResult([], detection_provenance=DetectionProvenance('auto', 'cpu', str(yolo), 1, 1280, .25),
                                   geometry_provenance=GeometryProvenance('auto', 'cpu', str(phase), 2, 0, 8))
        window.session.selection.replace(result)
        window.update_settings_status(window.settings())
        assert window.model_controls.settings_status.text().count('Matches pending settings') == 2
    finally:
        window.close(); app.processEvents()


def test_checkpoint_browser_paths_and_cancellation(monkeypatch, tmp_path):
    from recognition_lab.app import main_window

    root = main_window.PROJECT_ROOT
    window = main_window.MainWindow()
    try:
        field = window.model_controls.yolo_path
        calls = []
        selected = [str(root / 'models' / 'nested' / 'chosen.pt')]
        def choose(parent, title, initial):
            calls.append(initial)
            return selected[0], ''
        monkeypatch.setattr(main_window.QFileDialog, 'getOpenFileName', choose)
        field.setText('detection.pt')
        window.choose_path(field)
        assert calls[-1] == str(root / 'models' / 'detection.pt')
        assert field.text() == 'nested/chosen.pt'
        selected[0] = str(root / 'outside.pt')
        window.choose_path(field)
        assert calls[-1] == str(root / 'models' / 'nested' / 'chosen.pt')
        assert field.text() == selected[0]
        selected[0] = ''
        window.choose_path(field)
        assert field.text() == str(root / 'outside.pt')
        field.clear()
        window.choose_path(field)
        assert field.text() == ''
        assert main_window.Path(calls[-1]).is_dir()
    finally:
        window.close(); QApplication.processEvents()
