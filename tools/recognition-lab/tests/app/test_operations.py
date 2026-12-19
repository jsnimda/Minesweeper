import numpy as np
import pytest
from PySide6.QtCore import QThread
from PySide6.QtWidgets import QApplication, QMessageBox

from recognition_lab.app.main_window import MainWindow
from recognition_lab.app.operations import OperationController
from tests.support.operations import deliver


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_operation_delivery_order_threads_and_job_identity():
    app = QApplication.instance() or QApplication([])
    gui = app.thread()
    events = []
    logs = []
    generation = 7
    operations = OperationController(lambda: generation, lambda *args: logs.append(args))
    def record(*args):
        events.append((QThread.currentThread() == gui, *args))
    operations.started.connect(lambda op: record('start', op.job, op.label))
    operations.progress.connect(lambda key, message, job: record('progress', key, message, job))
    operations.succeeded.connect(lambda op, value: record('success', op.job, value))
    operations.finished.connect(lambda: record('finish', operations.active, operations.operation))

    def load(progress):
        record('work')
        progress('phase', 'warming')
        return 'loaded'

    operations.start_with_progress(load, lambda value: record('done', value),
                                   operation='phase model load', guard_generation=False)
    generation += 1
    first = operations.worker
    operations.start_worker(lambda: 'blocked', record)
    assert operations.worker is first and operations.current_job == 1
    assert first.generation == 7
    deliver(app, operations)
    assert events == [(True, 'start', 1, 'phase model load'), (False, 'work'),
                      (True, 'progress', 'phase', 'warming', 1), (True, 'done', 'loaded'),
                      (True, 'success', 1, 'loaded'), (True, 'finish', False, None)]
    events.clear()
    operations.start_with_progress(load, record, operation='load all models', guard_generation=False)
    first.progress.emit('phase', 'late')
    first.finished.emit()
    assert operations.active and operations.current_job == 2
    deliver(app, operations)
    assert events == [(True, 'start', 2, 'load all models'), (False, 'work'),
                      (True, 'progress', 'phase', 'warming', 2), (True, 'loaded'),
                      (True, 'success', 2, 'loaded'), (True, 'finish', False, None)]
    assert not logs


def test_failure_delivery_and_traceback_limit():
    app = QApplication.instance() or QApplication([])
    events = []
    operations = OperationController(lambda: 1, lambda *args: events.append(args))
    operations.failed.connect(lambda op, error, details: events.append((QThread.currentThread(), op, error, details)))
    operations.finished.connect(lambda: events.append(('finished', QThread.currentThread())))
    message = 'x' * 13000
    def fail():
        raise ValueError(message)
    operations.start_worker(fail, events.append)
    operation = operations.operation
    deliver(app, operations)
    assert events == [(app.thread(), operation, 'ValueError: ' + message, 'x' * 11999 + '\n'),
                      ('finished', app.thread())]


def test_window_rejects_close_and_drops_replaced_frame_completion(monkeypatch):
    from PIL import Image
    from recognition_lab.capture.frame import Frame

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    notices = []
    results = []
    monkeypatch.setattr(QMessageBox, 'information', lambda parent, *args: notices.append(args))
    try:
        window.show()
        window.actions['configuration'].trigger()
        assert window.configuration_dialog.isVisible()
        window.lifecycle_controller.preparation_summary = 'stale'
        window.operations.start_worker(lambda: 'old result', results.append)
        assert window.lifecycle_controller.preparation_summary is None
        assert window.statusBar().currentMessage() == 'Processing…'
        assert not window.model_controls.device.isEnabled()
        assert not window.configuration_dialog.isEnabled()
        assert not window.actions['configuration'].isEnabled()
        assert not window.close()
        assert notices == [('Processing', 'Wait for the current job to finish before closing.')]
        window.set_frame(Frame(np.array(Image.new('RGB', (32, 32))), None, 'replacement'))
        deliver(app, window.operations)
        assert not results
        assert 'recognition #1 | Obsolete completion ignored' in window.session_log.text()
        assert window.model_controls.device.isEnabled()
        assert window.configuration_dialog.isEnabled()
        assert window.actions['configuration'].isEnabled()
        assert window.statusBar().currentMessage() == 'Ready'
        window.capture_in_progress = True
        assert not window.close()
        assert notices[-1] == ('Capture', 'Wait for the current capture to finish before closing.')
    finally:
        window.capture_in_progress = False
        if window.operations.active:
            deliver(app, window.operations)
        window.close()
        app.processEvents()


def test_window_publishes_before_partial_failure_and_grid_logs(monkeypatch):
    from types import SimpleNamespace
    from recognition_lab.recognition.results import CompleteRecognition, Crop, GeometryResult, RecognitionResult

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    events = []
    monkeypatch.setattr(window, 'log_event', lambda *args: events.append(args))
    compact = SimpleNamespace(status='invalid', accepted=False, reasons=('bounds',))
    grid = GeometryResult(0, Crop((0, 0, 24, 24), False), compact)
    outcome = CompleteRecognition(RecognitionResult(grids=[grid]), None, 'failed',
                                  numeric_errors={0: ('error', 'details')}, geometry_error='unavailable')
    try:
        window.operations.finished.connect(lambda: events.append(('finished', window.statusBar().currentMessage())))
        window.operations.start_worker(lambda: outcome, lambda value: events.append(('published', value)),
                                       operation='all recognition')
        deliver(app, window.operations)
        assert events == [
            ('info', 'all recognition', 'Started', 1),
            ('published', outcome),
            ('warning', 'all recognition',
             'Completed with geometry failed; cell recognition failed; 1 numeric recognition failure(s)', 1),
            ('info', 'all recognition', "Grid 1: global invalid; accepted=False; reasons=('bounds',)", 1),
            ('finished', 'Ready'),
        ]
    finally:
        window.close()
        app.processEvents()


def test_individual_load_failure_during_capture_reaches_window_before_cleanup(monkeypatch):
    from recognition_lab.models import lifecycle_controller

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.model_controls.yolo_path.setText('custom_detection.pt')
    calls = []
    def fail(pipeline, configurations, progress, **kwargs):
        calls.append(('load', QThread.currentThread() == app.thread()))
        raise RuntimeError('invalid checkpoint')
    def warning(parent, title, error):
        calls.append((title, error, QThread.currentThread() == app.thread(),
                      window.lifecycle_controller.failures.get('yolo'), window.operations.active))
    monkeypatch.setattr(lifecycle_controller, 'load_configured', fail)
    monkeypatch.setattr(QMessageBox, 'warning', warning)
    try:
        window.capture_in_progress = True
        window.lifecycle_controller.load_all_models()
        assert not window.operations.active
        window.lifecycle_controller.model_action('yolo', True)
        from PIL import Image
        from recognition_lab.capture.frame import Frame
        window.set_frame(Frame(np.array(Image.new('RGB', (16, 16))), None, 'during load'))
        deliver(app, window.operations)
        assert calls == [('load', False), ('yolo model load failed', 'RuntimeError: invalid checkpoint',
                                           True, 'RuntimeError: invalid checkpoint', True)]
        assert 'Traceback (most recent call last)' in window.session_log.text()
        assert window.statusBar().currentMessage() == 'Ready'
        assert not window.actions['load_yolo'].isEnabled()
    finally:
        window.capture_in_progress = False
        if window.operations.active:
            deliver(app, window.operations)
        window.close()
        app.processEvents()
