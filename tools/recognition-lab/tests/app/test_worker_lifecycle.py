"""Exercise worker delivery guards without starting a thread or Qt application."""
from types import SimpleNamespace
from unittest.mock import Mock

from recognition_lab.history.recognition import RecognitionExecutionRecorder

from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance, stage_mismatches
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.app.main_window import MainWindow
from recognition_lab.app.operations import OperationController, Worker


def pending_operation(monkeypatch, window, fn, done, **options):
    monkeypatch.setattr(Worker, 'start', lambda self: None)
    operations = OperationController(lambda: window.generation, window.log_event)
    from tests.support.recognition import recognition_controller
    from recognition_lab.recognition.session import RecognitionSession
    window.operations = operations
    window.recognition_controller = recognition_controller(RecognitionSession(), Pipeline(), operations)
    operations.succeeded.connect(lambda op, result: MainWindow.operation_succeeded(window, op, result))
    operations.failed.connect(lambda op, error, details: MainWindow.operation_failed(window, op, error, details))
    operations.start_worker(fn, done, **options)
    return operations


def result_fixture():
    detection = Detection('grid', .9, (1.25, 2.5, 20.75, 22.5))
    det = DetectionProvenance('auto', 'cpu', '/model/yolo.pt', 1, 1280, .25)
    geo = GeometryProvenance('auto', 'cpu', '/model/phase.pt', 2, 20, 8)
    grid = GeometryResult(0, Crop((0, 0, 24, 24), False), None)
    return RecognitionResult([detection], [grid], detection_provenance=det, geometry_provenance=geo)


def test_failed_worker_does_not_replace_snapshot(monkeypatch):
    state = RecognitionSelection(); previous = result_fixture()
    state.replace(previous); selected = state.snapshot.roots[0].id; state.select(selected)
    before = state.snapshot
    warnings = []
    monkeypatch.setattr('recognition_lab.app.main_window.QMessageBox',
                        SimpleNamespace(warning=lambda parent, title, error: warnings.append(error)))
    window = SimpleNamespace(generation=4, log_event=lambda *args: None)
    def fail():
        raise RuntimeError('inference failed')
    operations = pending_operation(monkeypatch, window, fail, state.replace)
    successes = []
    operations.worker.succeeded.connect(lambda *args: successes.append(args))
    operations.worker.run()
    assert not successes
    assert warnings == ['RuntimeError: inference failed']
    assert state.snapshot is before and state.resolve() is previous.detections[0]
    assert state.selected == selected and state.snapshot.result.geometry_provenance is previous.geometry_provenance


def test_obsolete_worker_success_does_not_replace_current_snapshot(monkeypatch):
    state = RecognitionSelection(); current = result_fixture()
    state.replace(current); selected = state.snapshot.roots[0].id; state.select(selected)
    before = state.snapshot
    window = SimpleNamespace(generation=4, log_event=lambda *args: None)
    stale = result_fixture()
    operations = pending_operation(monkeypatch, window, lambda: stale, state.replace)
    successes, failures = [], []
    operations.worker.succeeded.connect(lambda *args: successes.append(args))
    operations.worker.failed.connect(lambda *args: failures.append(args))
    window.generation = 5
    operations.worker.run()
    assert successes == [(stale, 4, 1)] and not failures
    assert state.snapshot is before and state.selected == selected
    assert state.snapshot.result is current and state.snapshot.result.detection_provenance is current.detection_provenance


def test_obsolete_failure_and_wrong_job_do_not_disturb_current_operation(monkeypatch):
    warnings = []; logs = []; delivered = []
    monkeypatch.setattr('recognition_lab.app.main_window.QMessageBox', SimpleNamespace(warning=lambda *args: warnings.append(args)))
    window = SimpleNamespace(generation=4, log_event=lambda *args: logs.append(args))
    operations = pending_operation(monkeypatch, window, lambda: None, delivered.append)
    stale = operations.worker
    stale.finished.emit()
    operations.start_worker(lambda: None, delivered.append)
    window.generation = 5
    operations.worker.failed.emit('failure', 'details', 4, 2)
    stale.succeeded.emit(object(), 5, 1)
    stale.failed.emit('failure', 'details', 5, 1)
    assert not warnings and not delivered
    assert logs == [('warning', 'recognition', 'Obsolete failure ignored: details', 2),
                    ('info', 'operation', 'Obsolete completion ignored', 1),
                    ('warning', 'operation', 'Obsolete failure ignored: details', 1)]
    assert operations.operation.job == 2


def test_model_load_is_not_invalidated_by_image_generation(monkeypatch):
    delivered = []; logs = []
    window = SimpleNamespace(generation=4, log_event=lambda *args: logs.append(args))
    operations = pending_operation(monkeypatch, window, lambda: 'loaded', delivered.append,
                                   operation='model load', guard_generation=False)
    window.recognition_history = Mock(spec=RecognitionExecutionRecorder)
    worker, operation = operations.worker, operations.operation
    window.generation = 5
    worker.run()
    assert delivered == ['loaded']
    window.recognition_history.record_attempt_trace.assert_called_once_with(operation.job, worker.trace)
    window.recognition_history.succeeded.assert_called_once_with(operation)
    assert ('info', 'model load', 'Completed', operation.job) in logs


def test_finished_only_clears_own_worker(monkeypatch):
    window = SimpleNamespace(generation=1, log_event=lambda *args: None)
    operations = pending_operation(monkeypatch, window, lambda: None, lambda value: None)
    stale = operations.worker
    stale.finished.emit()
    operations.start_worker(lambda: None, lambda value: None)
    current = operations.worker
    updates = []
    operations.finished.connect(lambda: updates.append(True))
    stale.finished.emit()
    assert operations.worker is current and operations.operation.job == 2 and not updates


def test_close_during_worker_is_deferred(monkeypatch):
    messages = []; event = SimpleNamespace(ignore=lambda: messages.append('ignored'))
    monkeypatch.setattr('recognition_lab.app.main_window.QMessageBox', SimpleNamespace(information=lambda *args: messages.append('notice')))
    MainWindow.closeEvent(SimpleNamespace(capture_in_progress=False, operations=SimpleNamespace(active=True)), event)
    assert messages == ['notice', 'ignored']


def test_geometry_update_preserves_detection_provenance_selection_and_replaces_grid():
    state = RecognitionSelection(); previous = result_fixture()
    state.replace(previous); old_grid = previous.grids[0]
    state.select(state.snapshot.roots[0].children[0].id)
    next_geometry = GeometryProvenance('cpu', 'cpu', '/model/new-phase.pt', 3, 12, 8)
    new_grid = GeometryResult(0, Crop((0, 0, 24, 24), False), None)
    updated = RecognitionResult(list(previous.detections), [new_grid],
                                detection_provenance=previous.detection_provenance,
                                geometry_provenance=next_geometry)
    state.replace(updated, geometry_update=True)
    assert state.resolve() is previous.detections[0]
    assert state.snapshot.result.detection_provenance is previous.detection_provenance
    assert state.snapshot.result.geometry_provenance is next_geometry
    assert state.grid() is new_grid and state.grid() is not old_grid


def test_pending_settings_unload_and_replacement_preserve_snapshot():
    state = RecognitionSelection(); previous = result_fixture()
    state.replace(previous); identity = state.snapshot.roots[0].id; state.select(identity)
    snapshot = state.snapshot
    provenance = previous.detection_provenance
    assert 'confidence' in stage_mismatches(Settings(confidence=.5), provenance,
                                            provenance.checkpoint_path, 1, provenance.checkpoint_path)
    assert 'loaded model identity' in stage_mismatches(Settings(), provenance, None, None, provenance.checkpoint_path)
    assert 'loaded model identity' in stage_mismatches(Settings(), provenance,
                                                        provenance.checkpoint_path, 9, provenance.checkpoint_path)
    assert state.snapshot is snapshot and state.selected == identity
    assert state.resolve() is previous.detections[0] and previous.detection_provenance is provenance
