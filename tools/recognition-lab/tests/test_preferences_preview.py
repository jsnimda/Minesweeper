import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog

from recognition_lab.app import main_window as ui


@pytest.fixture
def window(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    yield window
    window.close()
    app.processEvents()
    ui.apply_appearance('system', window.system_style)


def select(dialog, appearance):
    dialog.appearance.setCurrentIndex(dialog.appearance.findData(appearance))


def test_preview_is_immediate_and_acceptance_persists(window, monkeypatch):
    applied = []
    apply = ui.apply_appearance

    def record(appearance, system_style):
        applied.append(appearance)
        apply(appearance, system_style)

    def interact(dialog):
        dialog.show()
        select(dialog, 'dark')
        assert applied[-1] == 'dark'
        QApplication.processEvents()
        assert QApplication.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert dialog.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert window.palette().color(QPalette.ColorRole.Window).name() == '#353535'
        assert window.app_settings.value('preferences/appearance') is None
        select(dialog, 'light')
        assert applied[-1] == 'light'
        QApplication.processEvents()
        assert dialog.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
        select(dialog, 'system')
        assert applied[-1] == 'system'
        select(dialog, 'dark')
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(ui, 'apply_appearance', record)
    monkeypatch.setattr(ui.PreferencesDialog, 'exec', interact)
    window.edit_preferences()
    window.app_settings.sync()
    assert applied == ['dark', 'light', 'system', 'dark', 'dark']
    assert window.preferences['appearance'] == 'dark'
    settings = ui.QSettings(window.app_settings.fileName(), ui.QSettings.Format.IniFormat)
    assert settings.value('preferences/appearance') == 'dark'


@pytest.mark.parametrize('dismiss', ['cancel', 'close', 'escape'])
def test_rejection_restores_original_without_writing(window, monkeypatch, dismiss):
    window.preferences['appearance'] = 'light'
    window.app_settings.setValue('preferences/appearance', 'light')
    window.app_settings.sync()
    window.apply_preferences()
    before = open(window.app_settings.fileName(), 'rb').read()
    applied = []
    apply = ui.apply_appearance

    def record(appearance, system_style):
        applied.append(appearance)
        apply(appearance, system_style)

    def interact(dialog):
        dialog.show()
        select(dialog, 'dark')
        select(dialog, 'system')
        select(dialog, 'dark')
        if dismiss == 'cancel':
            dialog.reject()
        elif dismiss == 'close':
            dialog.close()
        else:
            QTest.keyClick(dialog, Qt.Key.Key_Escape)
        assert dialog.result() == QDialog.DialogCode.Rejected
        return dialog.result()

    monkeypatch.setattr(ui, 'apply_appearance', record)
    monkeypatch.setattr(ui.PreferencesDialog, 'exec', interact)
    window.edit_preferences()
    window.app_settings.sync()
    assert applied == ['dark', 'system', 'dark', 'light']
    assert window.preferences['appearance'] == 'light'
    assert QApplication.palette().color(QPalette.ColorRole.Window).name() == '#efefef'
    assert open(window.app_settings.fileName(), 'rb').read() == before
