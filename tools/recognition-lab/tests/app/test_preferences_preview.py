import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QPushButton, QTabWidget

from recognition_lab.app import main_window as ui, preferences_controller

pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    yield window
    window.close()
    app.processEvents()
    preferences_controller.apply_appearance('system', 'system', window.preferences_controller.system_style)


def select(combo, value):
    combo.setCurrentIndex(combo.findData(value))


def test_preview_and_acceptance(window, monkeypatch):
    applied = []
    apply = preferences_controller.apply_appearance
    def record(widget, scheme, style):
        applied.append((widget, scheme))
        apply(widget, scheme, style)
    def interact(dialog):
        select(dialog.widget_style, 'fusion')
        select(dialog.color_scheme, 'dark')
        assert applied == [('fusion', 'system'), ('fusion', 'dark')]
        QApplication.processEvents()
        for widget in (QApplication.instance(), window, dialog, dialog.widget_style,
                       dialog.findChild(QPushButton), window.findChild(QTabWidget)):
            assert widget is not None
            assert widget.palette().color(QPalette.ColorRole.Window).name() == '#353535'
            assert widget.palette().color(QPalette.ColorRole.WindowText).name() == '#f0f0f0'
        assert window.app_settings.value('preferences/color_scheme') is None
        dialog.categories.setCurrentRow(2)
        assert dialog.values()['color_scheme'] == 'dark'
        dialog.accept()
        return dialog.result()
    monkeypatch.setattr(preferences_controller, 'apply_appearance', record)
    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', interact)
    window.preferences_controller.edit_preferences()
    QApplication.processEvents()
    for widget in (QApplication.instance(), window, window.findChild(QTabWidget)):
        assert widget.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert widget.palette().color(QPalette.ColorRole.WindowText).name() == '#f0f0f0'
    assert applied[-1] == ('fusion', 'dark')
    assert window.app_settings.value('preferences/widget_style') == 'fusion'
    assert window.app_settings.value('preferences/color_scheme') == 'dark'


@pytest.mark.parametrize('dismiss', ['cancel', 'close', 'escape'])
def test_rejection_restores_original(window, monkeypatch, dismiss):
    controller = window.preferences_controller
    controller.values.update(widget_style='fusion', color_scheme='light')
    controller.apply_preferences()
    applied = []
    apply = preferences_controller.apply_appearance
    def record(widget, scheme, style):
        applied.append((widget, scheme))
        apply(widget, scheme, style)
    def interact(dialog):
        select(dialog.color_scheme, 'dark')
        select(dialog.widget_style, 'system')
        if dismiss == 'cancel':
            dialog.reject()
        elif dismiss == 'close':
            dialog.close()
        else:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.result() == QDialog.DialogCode.Rejected
        return dialog.result()
    monkeypatch.setattr(preferences_controller, 'apply_appearance', record)
    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', interact)
    controller.edit_preferences()
    assert applied == [('fusion', 'dark'), ('system', 'dark'), ('fusion', 'light')]
    QApplication.processEvents()
    assert QApplication.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
    assert window.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
    assert controller.values['color_scheme'] == 'light'
    assert window.app_settings.value('preferences/color_scheme') is None


def test_saved_appearance_is_applied_on_startup(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    settings_dir = tmp_path / '.local'
    settings_dir.mkdir()
    settings = ui.QSettings(str(settings_dir / 'settings.ini'), ui.QSettings.Format.IniFormat)
    settings.setValue('preferences/widget_style', 'fusion')
    settings.setValue('preferences/color_scheme', 'dark')
    settings.sync()
    window = ui.MainWindow()
    try:
        app.processEvents()
        assert window.preferences_controller.values['color_scheme'] == 'dark'
        assert app.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert window.palette().color(QPalette.ColorRole.Window).name() == '#353535'
    finally:
        window.close()
        preferences_controller.apply_appearance('system', 'system', window.preferences_controller.system_style)
