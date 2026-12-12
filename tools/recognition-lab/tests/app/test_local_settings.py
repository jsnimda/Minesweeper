import pytest
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from recognition_lab.app import main_window as ui
from recognition_lab.app.preferences import DEFAULTS


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_local_settings_defaults_persistence_and_no_native_access(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    project = tmp_path / 'checkout'
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    monkeypatch.setattr(ui, 'PROJECT_ROOT', project)
    monkeypatch.chdir(elsewhere)
    calls = []

    def settings_spy(*args):
        calls.append(args)
        assert len(args) == 2 and args[1] == QSettings.Format.IniFormat
        return QSettings(*args)

    settings_spy.Format = QSettings.Format
    monkeypatch.setattr(ui, 'QSettings', settings_spy)
    window = ui.MainWindow()
    try:
        path = project / '.local' / 'settings.ini'
        assert calls == [(str(path), QSettings.Format.IniFormat)]
        assert window.app_settings.format() == QSettings.Format.IniFormat
        assert window.app_settings.fileName() == str(path)
        assert window.preferences_controller.values == DEFAULTS
        window.app_settings.setValue('preferences/toolbar', 'icons')
        window.resize(1100, 700)
        window.workspace_controller.save_workspace()
        geometry = window.app_settings.value('workspace/geometry')
        state = window.app_settings.value('workspace/state')
        assert geometry and state
    finally:
        window.close()
        app.processEvents()

    other = QSettings(str(path), QSettings.Format.IniFormat)
    assert other.value('preferences/toolbar') == 'icons'
    assert other.value('workspace/geometry') == geometry
    assert other.value('workspace/state') == state
    restored_values = []
    restore_geometry = ui.MainWindow.restoreGeometry
    restore_state = ui.MainWindow.restoreState
    def record_geometry(window, value):
        restored_values.append(('geometry', value))
        return restore_geometry(window, value)
    def record_state(window, value, version):
        restored_values.append(('state', value))
        return restore_state(window, value, version)
    monkeypatch.setattr(ui.MainWindow, 'restoreGeometry', record_geometry)
    monkeypatch.setattr(ui.MainWindow, 'restoreState', record_state)
    restored = ui.MainWindow()
    try:
        assert restored.preferences_controller.values['toolbar'] == 'icons'
        assert restored_values == [('geometry', geometry), ('state', state)]
    finally:
        restored.close()
        app.processEvents()
    assert all(args == (str(path), QSettings.Format.IniFormat) for args in calls)


def test_settings_locations_are_isolated(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'first')
    first = ui.MainWindow()
    try:
        first.app_settings.setValue('preferences/toolbar', 'text')
        first.workspace_controller.save_workspace()
    finally:
        first.close()
        app.processEvents()
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path / 'second')
    second = ui.MainWindow()
    try:
        assert second.preferences_controller.values == DEFAULTS
        assert second.app_settings.value('workspace/geometry') is None
    finally:
        second.close()
        app.processEvents()
