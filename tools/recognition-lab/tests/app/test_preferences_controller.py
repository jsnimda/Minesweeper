import pytest
from PySide6.QtCore import QEvent, QSettings, Qt
from PySide6.QtWidgets import QApplication, QPushButton

from recognition_lab.app.main_window import MainWindow
from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog
from recognition_lab.app.preferences_controller import PreferencesController


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_invalid_settings_fall_back_without_rewriting(tmp_path):
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('preferences/appearance', 'unknown')
    settings.setValue('preferences/toolbar', 'unsupported')
    settings.setValue('preferences/tooltips', 'false')
    controller = PreferencesController(settings, None, 'Fusion', lambda style: None, lambda: None)
    assert controller.values == {**DEFAULTS, 'tooltips': False}
    assert all(type(controller.values[key]) is type(value) for key, value in DEFAULTS.items())
    assert settings.value('preferences/appearance') == 'unknown'
    assert settings.value('preferences/toolbar') == 'unsupported'
    assert not settings.contains('preferences/warm_up_models')


@pytest.mark.parametrize(('toolbar', 'style'), [
    ('both', Qt.ToolButtonStyle.ToolButtonTextBesideIcon),
    ('icons', Qt.ToolButtonStyle.ToolButtonIconOnly),
    ('text', Qt.ToolButtonStyle.ToolButtonTextOnly),
])
def test_accepted_preferences_and_restore_defaults(monkeypatch, toolbar, style):
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.model_controls.yolo_path.setText('custom_detection.pt')
    controller = window.preferences_controller
    calls = []
    monkeypatch.setattr(window.lifecycle_controller, 'load_all_models', lambda: calls.append('load'))
    try:
        assert controller.values == DEFAULTS
        assert controller.settings is window.app_settings
        button = window.bar.widgetForAction(window.actions['open_image'])
        tooltip = QEvent(QEvent.Type.ToolTip)
        assert not window.eventFilter(button, tooltip)

        def change(dialog):
            dialog.toolbar.setCurrentIndex(dialog.toolbar.findData(toolbar))
            dialog.tooltips.setChecked(False)
            assert dialog.auto_run_recognition.isChecked()
            assert dialog.categories.item(0).text() == 'General'
            assert dialog.auto_run_recognition.parentWidget() is dialog.pages.widget(0).widget()
            assert dialog.warm_up_models.parentWidget() is dialog.pages.widget(0).widget()
            dialog.auto_run_recognition.setChecked(False)
            dialog.auto_load_models.setChecked(True)
            dialog.warm_up_models.setChecked(False)
            dialog.restore.setChecked(False)
            dialog.accept()
            return dialog.result()

        monkeypatch.setattr(PreferencesDialog, 'exec', change)
        window.actions['preferences'].trigger()
        assert window.bar.toolButtonStyle() == style
        assert window.eventFilter(button, tooltip)
        assert not window.eventFilter(QPushButton(), tooltip)
        assert not controller.restore_workspace_enabled()
        assert not window.lifecycle_controller.warm_up()
        assert controller.auto_load_models()
        assert controller._read_preferences()['auto_run_recognition'] is False
        assert window.operations.current_job == 0

        def cancel(dialog):
            dialog.restore_defaults()
            assert dialog.auto_run_recognition.isChecked()
            dialog.reject()
            return dialog.result()

        monkeypatch.setattr(PreferencesDialog, 'exec', cancel)
        controller.edit_preferences()
        assert controller.values['auto_run_recognition'] is False
        assert controller._read_preferences()['auto_run_recognition'] is False
        window.show()
        app.processEvents()
        assert calls == ['load'] and window._startup_load_enabled
        for key, value in controller.values.items():
            assert window.app_settings.value('preferences/' + key, type=type(value)) == value

        def restore(dialog):
            dialog.restore_defaults()
            dialog.accept()
            return dialog.result()

        monkeypatch.setattr(PreferencesDialog, 'exec', restore)
        controller.edit_preferences()
        assert controller.values == DEFAULTS
        assert window.bar.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        assert not window.eventFilter(button, tooltip)
        assert window.lifecycle_controller.warm_up()
        for key, value in DEFAULTS.items():
            assert window.app_settings.value('preferences/' + key, type=type(value)) == value
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize(('old', 'widget', 'scheme'), [
    ('system', 'system', 'system'), ('system_light', 'system', 'light'),
    ('system_dark', 'system', 'dark'), ('fusion', 'fusion', 'system'),
    ('light', 'fusion', 'light'), ('dark', 'fusion', 'dark'),
])
def test_legacy_appearance_migration_and_independent_loading(tmp_path, old, widget, scheme):
    settings = QSettings(str(tmp_path / 'settings.ini'), QSettings.Format.IniFormat)
    settings.setValue('preferences/appearance', old)
    settings.setValue('preferences/tooltips', False)
    controller = PreferencesController(settings, None, 'Fusion', lambda style: None, lambda: None)
    assert (controller.values['widget_style'], controller.values['color_scheme']) == (widget, scheme)
    assert controller.values['tooltips'] is False
    settings.setValue('preferences/widget_style', 'fusion')
    settings.setValue('preferences/color_scheme', 'light')
    reloaded = PreferencesController(settings, None, 'Fusion', lambda style: None, lambda: None)
    assert (reloaded.values['widget_style'], reloaded.values['color_scheme']) == ('fusion', 'light')
