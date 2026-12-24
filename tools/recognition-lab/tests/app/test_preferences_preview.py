import pytest
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QDialogButtonBox, QPushButton, QTabWidget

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
    opened = []
    exec_dialog = preferences_controller.PreferencesDialog.exec
    apply = preferences_controller.apply_appearance
    def record(widget, scheme, style):
        applied.append((widget, scheme))
        apply(widget, scheme, style)
    def interact(dialog):
        opened.append(dialog)
        assert dialog.parentWidget() is window
        assert dialog.categories.currentItem().text() == 'General'
        assert dialog.pages.currentIndex() == 0
        select(dialog.toolbar, 'icons')
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        select(dialog.widget_style, 'fusion')
        select(dialog.color_scheme, 'dark')
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
        select(dialog.toolbar, 'text')
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
        assert applied == [('fusion', 'system'), ('fusion', 'dark')]
        QApplication.processEvents()
        for widget in (QApplication.instance(), window, dialog, dialog.widget_style,
                       dialog.findChild(QPushButton), window.findChild(QTabWidget)):
            assert widget is not None
            assert widget.palette().color(QPalette.ColorRole.Window).name() == '#353535'
            assert widget.palette().color(QPalette.ColorRole.WindowText).name() == '#f0f0f0'
        assert window.app_settings.value('preferences/color_scheme') is None
        assert window.app_settings.value('preferences/toolbar') is None
        dialog.categories.setCurrentRow(2)
        assert dialog.values()['color_scheme'] == 'dark'
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
        dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Ok).click()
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
    assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
    assert window.app_settings.value('preferences/toolbar') == 'text'

    def close_window(dialog):
        def shutdown():
            try:
                assert dialog.isModal() and dialog.isVisible()
                assert window.close()
                assert not dialog.isVisible()
            finally:
                if dialog.isVisible():
                    dialog.reject()

        assert dialog is opened[0]
        assert dialog.categories.currentItem().text() == 'Image Viewer'
        assert dialog.pages.currentIndex() == 2
        assert dialog.values() == window.preferences_controller.values
        window.show()
        QTimer.singleShot(0, shutdown)
        return exec_dialog(dialog)

    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', close_window)
    window.preferences_controller.edit_preferences()
    assert opened[0].result() == QDialog.DialogCode.Rejected
    assert not opened[0].isVisible()
    assert not window.isVisible()


@pytest.mark.parametrize('dismiss', ['cancel', 'close', 'escape'])
def test_rejection_restores_original(window, monkeypatch, dismiss):
    controller = window.preferences_controller
    controller.values.update(widget_style='fusion', color_scheme='light', toolbar='icons')
    controller.apply_preferences()
    window.app_settings.setValue('preferences/toolbar', 'icons')
    applied = []
    opened = []
    exec_dialog = preferences_controller.PreferencesDialog.exec
    apply = preferences_controller.apply_appearance
    def record(widget, scheme, style):
        applied.append((widget, scheme))
        apply(widget, scheme, style)
    def interact(dialog):
        opened.append(dialog)
        dialog.categories.setCurrentRow(1)
        select(dialog.toolbar, 'text')
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
        select(dialog.color_scheme, 'dark')
        select(dialog.widget_style, 'system')
        assert window.app_settings.value('preferences/toolbar') == 'icons'
        window.actions['preferences'].trigger()
        assert len(opened) == 1
        assert dialog.toolbar.currentData() == 'text'
        assert dialog.pages.currentIndex() == 1
        if dismiss == 'cancel':
            dialog.findChild(QDialogButtonBox).button(QDialogButtonBox.StandardButton.Cancel).click()
        elif dismiss == 'close':
            dialog.close()
        else:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.result() == QDialog.DialogCode.Rejected

    def run_dialog(dialog):
        assert not opened

        def dismiss_dialog():
            try:
                interact(dialog)
            finally:
                if dialog.isVisible():
                    dialog.reject()

        QTimer.singleShot(0, dismiss_dialog)
        return exec_dialog(dialog)

    monkeypatch.setattr(preferences_controller, 'apply_appearance', record)
    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', run_dialog)
    controller.edit_preferences()
    assert applied == [('fusion', 'dark'), ('system', 'dark'), ('fusion', 'light')]
    QApplication.processEvents()
    assert QApplication.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
    assert window.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
    assert controller.values['color_scheme'] == 'light'
    assert controller.values['toolbar'] == 'icons'
    assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert window.app_settings.value('preferences/toolbar') == 'icons'
    assert window.app_settings.value('preferences/color_scheme') is None

    controller.values['tooltips'] = False
    applied.clear()

    def reopen(dialog):
        assert dialog is opened[0]
        assert dialog.categories.currentItem().text() == 'Appearance'
        assert dialog.pages.currentIndex() == 1
        assert dialog.values() == controller.values
        assert applied == []
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', reopen)
    controller.edit_preferences()


def test_restore_defaults_previews_toolbar_without_persisting(window, monkeypatch):
    controller = window.preferences_controller
    controller.values['toolbar'] = 'icons'
    controller.apply_preferences()
    window.app_settings.setValue('preferences/toolbar', 'icons')

    def interact(dialog):
        dialog.restore_defaults()
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        assert window.app_settings.value('preferences/toolbar') == 'icons'
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(preferences_controller.PreferencesDialog, 'exec', interact)
    controller.edit_preferences()
    assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonIconOnly
    assert window.app_settings.value('preferences/toolbar') == 'icons'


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
