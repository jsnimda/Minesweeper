"""Offscreen behavior of the modeless categorized settings dialog."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QScrollArea, QSpinBox

from recognition_lab.app.configuration_dialog import CATEGORIES
from recognition_lab.app.main_window import MainWindow


def test_categories_existing_controls_and_modeless_lifecycle(app, isolate_window_project_root):
    window = MainWindow()
    try:
        dialog = window.configuration_dialog
        assert not dialog.isModal()
        assert [dialog.categories.item(i).text() for i in range(dialog.categories.count())] == list(CATEGORIES)
        for i, category in enumerate(CATEGORIES):
            dialog.categories.setCurrentRow(i)
            assert dialog.pages.currentIndex() == i
            page = dialog.pages.widget(i)
            assert isinstance(page, QScrollArea) and page.widgetResizable()
            assert dialog.forms[category].parentWidget() is page.widget()
        window.actions['configuration'].trigger()
        assert dialog.isVisible()
        dialog.resize(420, 300)
        dialog.categories.setCurrentRow(CATEGORIES.index('Recognition'))
        controls = window.model_controls
        controls.imgsz.setValue(640)
        controls.batch_size.setValue(3)
        controls.device.setCurrentText('cpu')
        assert window.settings().imgsz == 640 and window.settings().batch_size == 3
        assert window.app_settings.value('models/imgsz', type=int) == 640
        assert window.app_settings.value('models/batch_size', type=int) == 3
        dialog.categories.setCurrentRow(CATEGORIES.index('Capture'))
        window.backend.setCurrentText('Qt')
        window.highres.setChecked(False)
        dialog.close()
        assert not dialog.isVisible()
        window.actions['configuration'].trigger()
        assert window.configuration_dialog is dialog
        assert controls.imgsz.value() == 640 and window.backend.currentText() == 'Qt'
        assert not window.highres.isChecked()
    finally:
        window.close(); app.processEvents()


def test_planned_controls_are_isolated_from_settings(app, isolate_window_project_root):
    window = MainWindow()
    try:
        dialog = window.configuration_dialog
        before = {key: window.app_settings.value(key) for key in window.app_settings.allKeys()}
        assert set(category for category, _ in dialog.planned_controls) == set(CATEGORIES)
        assert len(dialog.planned_controls) >= 24
        for widget in dialog.planned_controls.values():
            assert not widget.isEnabled() and widget.property('plannedSetting')
            assert 'not implemented' in widget.toolTip()
            # Even programmatic changes have no effect on application settings.
            if isinstance(widget, QComboBox) and widget.count() > 1:
                widget.setCurrentIndex(1)
            elif isinstance(widget, QSpinBox):
                widget.setValue(7)
            elif isinstance(widget, QCheckBox):
                widget.setChecked(True)
        after = {key: window.app_settings.value(key) for key in window.app_settings.allKeys()}
        assert after == before
        assert window.settings().batch_size == window.model_controls.batch_size.value()
        assert window.model_controls.batch_size.isEnabled()
    finally:
        window.close(); app.processEvents()


def test_existing_solver_controls_and_settings_restore(app, isolate_window_project_root):
    window = MainWindow()
    try:
        dialog = window.configuration_dialog
        window.open_solver_settings()
        assert window.solver_dashboard.settings_toggle.isChecked()
        window.solver_dashboard.mode.setCurrentIndex(window.solver_dashboard.mode.findData('probability'))
        window.solver_dashboard.budget.setValue(1234)
        assert window.solver_settings().mode == 'probability'
        assert window.solver_settings().node_budget == 1234
        window.model_controls.imgsz.setValue(704)
        window.model_controls.batch_size.setValue(5)
        dialog.close()
        restored = MainWindow()
        try:
            assert restored.model_controls.imgsz.value() == 704
            assert restored.model_controls.batch_size.value() == 5
            # Solver controls were never persisted and keep their existing defaults.
            assert restored.solver_dashboard.budget.value() == 10000
        finally:
            restored.close()
    finally:
        window.close(); app.processEvents()


def test_historical_preview_keeps_configuration_disabled(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.history_panel.select_record('O-006')
        assert window.history_viewer.active
        assert not window.configuration_dialog.isEnabled()
        assert not window.actions['configuration'].isEnabled()
        window.history_panel.return_to_live()
        assert window.configuration_dialog.isEnabled()
        assert window.actions['configuration'].isEnabled()
    finally:
        window.close(); app.processEvents()
