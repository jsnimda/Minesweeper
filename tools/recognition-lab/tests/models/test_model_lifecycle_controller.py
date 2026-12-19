import pytest
from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication

from recognition_lab.app import main_window
from recognition_lab.models import lifecycle_controller
from recognition_lab.models.configuration import PreparationOutcome


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_worker_progress_completion_and_summary_are_delivered_on_gui_thread(monkeypatch):
    app = QApplication.instance() or QApplication([])
    window = main_window.MainWindow()
    gui = app.thread()
    observed = []
    try:
        for key in ('phase', 'cell', 'numeric'):
            window.model_controls.checkpoint_field(key).clear()
        window.model_controls.yolo_path.setText('custom.pt')
        controller = window.lifecycle_controller
        def load(pipeline, configurations, progress, **kwargs):
            observed.append(('load', QThread.currentThread() == gui))
            progress('yolo', 'Preparing fixture')
            return [PreparationOutcome('yolo', 'failed', 'disabled', False, False, 'fixture', 'fixture')]
        monkeypatch.setattr(lifecycle_controller, 'load_configured', load)
        log = window.log_event
        def record_log(*args):
            if len(args) > 2 and 'Preparing fixture' in args[2]:
                observed.append(('progress', QThread.currentThread() == gui))
            return log(*args)
        monkeypatch.setattr(window, 'log_event', record_log)
        update = controller.update_loaded
        def record_update():
            observed.append(('completion', QThread.currentThread() == gui))
            update()
        monkeypatch.setattr(controller, 'update_loaded', record_update)
        loop = QEventLoop()
        timeout = QTimer(); timeout.setSingleShot(True); timeout.timeout.connect(loop.quit); timeout.start(5000)
        window.operations.finished.connect(loop.quit)
        controller.load_all_models()
        assert window.operations.worker is not None
        loop.exec()
        assert timeout.isActive()
        assert ('load', False) in observed and ('progress', True) in observed and ('completion', True) in observed
        assert controller.failures['yolo'] == 'fixture'
        assert '1 load failed' in window.statusBar().currentMessage()
        assert controller.consume_preparation_summary() is None
    finally:
        window.close(); app.processEvents()
