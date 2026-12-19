import pytest
from PySide6.QtCore import QEventLoop, QSettings, QTimer
from PySide6.QtWidgets import QApplication, QDialog

from recognition_lab.app import main_window as ui
from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def project(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    root = tmp_path / 'checkout'
    root.mkdir()
    monkeypatch.setattr(ui, 'PROJECT_ROOT', root)
    yield root
    app.processEvents()


def set_settings(project, values):
    folder = project / '.local'
    folder.mkdir(exist_ok=True)
    settings = QSettings(str(folder / 'settings.ini'), QSettings.Format.IniFormat)
    for key, value in values.items():
        settings.setValue(key, value)
    settings.sync()


def close(window):
    window.close()
    QApplication.processEvents()


def test_preference_defaults_accept_cancel_and_restore(project, monkeypatch):
    window = ui.MainWindow()
    try:
        assert DEFAULTS['auto_load_models'] is True
        assert window.preferences_controller.values['auto_load_models'] is True
        calls = []
        monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append(True))
        def accept(dialog):
            dialog.auto_load_models.setChecked(True)
            dialog.accept()
            return dialog.result()
        monkeypatch.setattr(PreferencesDialog, 'exec', accept)
        window.preferences_controller.edit_preferences()
        window.app_settings.sync()
        assert window.preferences_controller.values['auto_load_models'] is True
        assert window.app_settings.value('preferences/auto_load_models', type=bool) is True
        assert not calls
        def cancel(dialog):
            dialog.auto_load_models.setChecked(False)
            dialog.reject()
            return dialog.result()
        monkeypatch.setattr(PreferencesDialog, 'exec', cancel)
        window.preferences_controller.edit_preferences()
        assert window.preferences_controller.values['auto_load_models'] is True
        assert window.app_settings.value('preferences/auto_load_models', type=bool) is True
        dialog = PreferencesDialog(window.preferences_controller.values)
        assert dialog.auto_load_models.isChecked()
        dialog.auto_load_models.setChecked(False)
        dialog.restore_defaults()
        assert dialog.auto_load_models.isChecked()
        assert dialog.values() == DEFAULTS
        assert dialog.result() == QDialog.DialogCode.Rejected
        restored = ui.MainWindow()
        try:
            assert restored.preferences_controller.values['auto_load_models'] is True
        finally:
            close(restored)
    finally:
        close(window)


def test_disabled_never_schedules_even_if_preference_changes(project, monkeypatch):
    set_settings(project, {'preferences/auto_load_models': False})
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append(True))
    try:
        window.preferences_controller.values['auto_load_models'] = True
        window.show(); QApplication.processEvents()
        window.hide(); window.show(); QApplication.processEvents()
        assert calls == []
    finally:
        close(window)


def test_enabled_is_deferred_until_show_and_runs_once(project, monkeypatch):
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append(window.isVisible()))
    try:
        QApplication.processEvents()
        assert calls == []
        window.show()
        assert calls == []
        QApplication.processEvents()
        assert calls == [True]
        window.hide(); window.show(); QApplication.processEvents()
        assert calls == [True]
    finally:
        close(window)


def test_no_configured_checkpoints_skips_startup_operation(project, monkeypatch):
    values = {'preferences/auto_load_models': True}
    values.update({f'models/{key}/path': '' for key in ('yolo', 'phase', 'cell', 'numeric')})
    set_settings(project, values)
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append(True))
    try:
        window.show(); QApplication.processEvents()
        assert calls == []
    finally:
        close(window)


def test_restored_modified_profile_uses_working_configuration(project, monkeypatch):
    first = ui.MainWindow()
    try:
        ident = first.configuration_controller.profiles.create('Saved', first.configuration_controller.model_configuration())
        first.configuration_controller.profiles.select(ident)
        first.model_controls.imgsz.setValue(640)
        first.model_controls.yolo_path.setText('models/working.pt')
        first.app_settings.setValue('preferences/auto_load_models', True)
        first.app_settings.sync()
        saved = dict(first.configuration_controller.profiles.profiles[ident]['config'])
    finally:
        close(first)
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append((window.configuration_controller.model_configuration(), window.configuration_controller.profile_is_modified())))
    try:
        window.show(); QApplication.processEvents()
        assert len(calls) == 1
        config, modified = calls[0]
        assert config['imgsz'] == 640 and config['yolo/path'] == 'models/working.pt'
        assert modified and window.configuration_controller.profiles.selected == ident
        assert window.configuration_controller.profiles.profiles[ident]['config'] == saved
        assert all(getattr(window.pipeline, key) is None for key in ('yolo', 'phase', 'cell', 'numeric'))
    finally:
        close(window)


@pytest.mark.parametrize('blocked', ['worker', 'capture', 'closed'])
def test_pending_startup_skips_busy_or_closed_window(project, monkeypatch, blocked):
    set_settings(project, {'preferences/auto_load_models': True})
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append(True))
    try:
        window.show()
        if blocked == 'worker':
            from recognition_lab.app.operations import Worker
            monkeypatch.setattr(Worker, 'start', lambda self: None)
            window.operations.start_worker(lambda: None, lambda value: None)
        elif blocked == 'capture': window.capture_in_progress = True
        else: window.close()
        QApplication.processEvents()
        assert not calls
        if blocked == 'worker':
            window.operations.worker.finished.emit()
        window.capture_in_progress = False
        QApplication.processEvents()
        assert not calls
    finally:
        if window.operations.active:
            window.operations.worker.finished.emit()
        window.capture_in_progress = False
        close(window)


def test_manual_load_all_remains_available_when_disabled(project, monkeypatch):
    window = ui.MainWindow()
    calls = []
    monkeypatch.setattr(window.operations, 'start_with_progress', lambda fn, done, **kwargs: calls.append(kwargs))
    try:
        assert window.actions['load_all_models'].isEnabled()
        window.actions['load_all_models'].trigger()
        assert len(calls) == 1 and calls[0]['operation'] == 'load all models'
    finally:
        close(window)


def test_startup_runs_existing_worker_and_isolates_failures(project, monkeypatch):
    values = {'preferences/auto_load_models': True, 'models/yolo/path': 'ok.pt',
              'models/phase/path': 'missing.pt', 'models/cell/path': '', 'models/numeric/path': ''}
    set_settings(project, values)
    (project / 'ok.pt').write_bytes(b'checkpoint')
    window = ui.MainWindow()
    loaded = []
    def load_yolo(path):
        loaded.append(path)
        window.pipeline.yolo = object()
        window.pipeline.yolo_path = project / 'ok.pt'
        window.pipeline.yolo_id = 1
    monkeypatch.setattr(window.pipeline, 'load_yolo', load_yolo)
    try:
        assert not loaded
        window.show()
        QApplication.processEvents()
        assert window.operations.worker is not None
        loop = QEventLoop()
        poll = QTimer()
        poll.timeout.connect(lambda: loop.quit() if window.operations.worker is None else None)
        poll.start(10)
        QTimer.singleShot(5000, loop.quit)
        loop.exec()
        poll.stop()
        QApplication.processEvents()
        assert loaded == [str(project / 'ok.pt')]
        assert window.pipeline.yolo_id == 1 and window.pipeline.phase is None
        assert 'phase' in window.lifecycle_controller.failures
        assert 'yolo: loaded' in window.session_log.text()
        assert 'phase: failed' in window.session_log.text()
    finally:
        close(window)
