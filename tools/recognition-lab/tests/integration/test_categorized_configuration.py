"""Offscreen behavior of the modeless categorized settings dialog."""
from PySide6.QtWidgets import QCheckBox, QComboBox, QPushButton, QScrollArea, QSpinBox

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


def test_configuration_layout_and_scrolling(app, isolate_window_project_root):
    window = MainWindow()
    try:
        dialog = window.configuration_dialog
        dialog.resize(500, 300)
        dialog.show()
        dialog.categories.setCurrentRow(CATEGORIES.index('Recognition'))
        app.processEvents()
        scroll = dialog.pages.currentWidget()
        sidebar_geometry = dialog.categories.geometry()
        margins = dialog.layout().contentsMargins()
        assert dialog.layout().count() == 1
        assert dialog.categories.mapTo(dialog, dialog.categories.rect().topLeft()).y() <= margins.top() + 2
        assert dialog.pages.mapTo(dialog, dialog.pages.rect().topLeft()).y() <= margins.top() + 2
        assert dialog.categories.height() >= dialog.height() - margins.top() - margins.bottom() - 2
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        app.processEvents()
        assert dialog.categories.geometry() == sidebar_geometry
        assert scroll.verticalScrollBar().value() > 0

        dialog.categories.setCurrentRow(CATEGORIES.index('Performance'))
        app.processEvents()
        page = dialog.pages.currentWidget().widget()
        heading = page.layout().itemAt(0).widget()
        assert heading.y() <= page.layout().contentsMargins().top() + 2
        assert page.layout().itemAt(page.layout().count() - 1).spacerItem() is not None
        old_height = dialog.categories.height()
        dialog.resize(500, 500)
        app.processEvents()
        assert dialog.categories.height() > old_height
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
        window.show()
        window.inspection_dock.close()
        dialog.categories.setCurrentRow(CATEGORIES.index('Solver'))
        button = next(button for button in dialog.pages.currentWidget().findChildren(QPushButton)
                      if button.text() == 'Open Solver settings')
        button.click()
        assert window.inspection_dock.isVisible()
        assert window.inspection_tabs.currentWidget() is window.solver_panel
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
        from recognition_lab.capture.frame import Frame
        import numpy as np
        frame = Frame(np.zeros((4, 4, 3), dtype=np.uint8), None, 'test')
        window.set_frame(frame)
        context = window.history_recorder.record_acquisition(frame, source_type='test', source_description='test')
        window.history_panel.refresh()
        window.history_panel.select_record(context.id)
        assert window.history_viewer.active
        assert not window.configuration_dialog.isEnabled()
        assert not window.actions['configuration'].isEnabled()
        window.history_panel.return_to_live()
        assert window.configuration_dialog.isEnabled()
        assert window.actions['configuration'].isEnabled()
    finally:
        window.close(); app.processEvents()


def test_planned_options_examples_and_functional_settings_remain_separate(app, isolate_window_project_root):
    window = MainWindow()
    try:
        dialog = window.configuration_dialog
        controls = dialog.planned_controls
        options = {
            ('Capture', 'Capture region'): ('Full source', 'Entire grid', 'Bounded region', 'Multiple regions', 'Adaptive'),
            ('Recognition', 'Recognition scope'): ('Full board', 'Changed cells', 'Captured region'),
            ('Solver', 'Solver backend'): ('Python', 'Rust'),
            ('Solver', 'Probability method'): ('Auto', 'Local', 'Global', 'Prior-weighted local'),
            ('Gameplay', 'Gameplay execution'): ('Single step', 'Iteration-limited', 'Time-limited', 'Continuous'),
            ('History', 'Image storage'): ('Lossless WebP', 'PNG', 'Raw'),
        }
        for key, expected in options.items():
            widget = controls[key]
            assert not widget.isEnabled()
            assert tuple(widget.itemText(i) for i in range(widget.count())) == expected
            assert 'not a production default' in widget.toolTip()
        numbers = {
            ('Capture', 'Region padding'): (1, ' cell', 0),
            ('Recognition', 'Future recognition batch size'): (128, ' inputs', 1),
            ('Validation', 'Maximum recapture retries'): (3, ' retries', 0),
            ('Validation', 'Retry delay'): (30, ' ms', 0),
            ('Gameplay', 'Iteration limit'): (10, ' iterations', 1),
            ('Gameplay', 'Execution time limit'): (10, ' s', 1),
            ('History', 'Checkpoint interval'): (50, ' captures', 1),
        }
        for key, (value, suffix, minimum) in numbers.items():
            widget = controls[key]
            assert not widget.isEnabled() and widget.value() == value
            assert widget.minimum() == minimum and widget.maximum() >= value
            assert widget.suffix() == suffix
        # The real geometry batching control is separate, enabled, and persists as before.
        actual = window.model_controls.batch_size
        actual.setValue(7)
        before = {key: window.app_settings.value(key) for key in window.app_settings.allKeys()}
        controls[('Recognition', 'Future recognition batch size')].setValue(333)
        controls[('Solver', 'Solver backend')].setCurrentIndex(1)
        assert window.settings().batch_size == 7 and actual.isEnabled()
        assert {key: window.app_settings.value(key) for key in window.app_settings.allKeys()} == before
        assert window.app_settings.value('models/batch_size', type=int) == 7
        restored = MainWindow()
        try:
            assert restored.model_controls.batch_size.value() == 7
            assert restored.configuration_dialog.planned_controls[('Recognition', 'Future recognition batch size')].value() == 128
        finally:
            restored.close()
    finally:
        window.close(); app.processEvents()


def test_run_configuration_naming_and_preference_ownership(app, isolate_window_project_root, monkeypatch):
    from recognition_lab.app.preferences import DEFAULTS, PreferencesDialog

    window = MainWindow()
    try:
        action = window.actions['configuration']
        assert action.text() == 'Run Configuration…'
        assert action.iconText() == 'Run Configuration'
        assert 'execution' in action.toolTip().lower()
        models_menu = next(item.menu() for item in window.menuBar().actions() if item.text() == 'Models')
        assert action in models_menu.actions() and window.configuration_button.defaultAction() is action
        assert window.configuration_dialog.windowTitle() == 'Run Configuration'
        assert tuple(window.configuration_dialog.forms) == (
            'Capture', 'Recognition', 'Validation', 'Solver', 'Gameplay', 'History', 'Performance')
        planned = window.configuration_dialog.planned_controls
        assert ('History', 'History memory budget') not in planned
        assert not any(category == 'General' for category, _ in planned)
        for name in ('Image storage', 'Deduplication', 'Checkpoint interval'):
            assert ('History', name) in planned
        captured = {}

        def accept_with_planned_changes(dialog):
            captured['values'] = dialog.values()
            workspace = dialog.planned_controls['Workspace mode']
            budget = dialog.planned_controls['History memory budget']
            assert not workspace.isEnabled() and not budget.isEnabled()
            assert [workspace.itemText(i) for i in range(workspace.count())] == ['Recognition', 'Solver']
            assert budget.value() == 512 and budget.suffix() == ' MiB'
            assert all('not a production default' in w.toolTip() for w in (workspace, budget))
            workspace.setCurrentIndex(1); budget.setValue(999)
            dialog.restore_defaults()
            assert dialog.values() == DEFAULTS
            dialog.accept()
            return dialog.result()

        monkeypatch.setattr(PreferencesDialog, 'exec', accept_with_planned_changes)
        window.actions['preferences'].trigger()
        assert captured['values'] == DEFAULTS
        assert window.preferences_controller.values == DEFAULTS
        assert {key for key in window.app_settings.allKeys() if key.startswith('preferences/')} == {
            'preferences/' + key for key in DEFAULTS}
        assert not window.app_settings.contains('preferences/workspace_mode')
        assert not window.app_settings.contains('preferences/history_memory_budget')
        assert window.actions['preferences'].toolTip() == 'Change application-wide preferences'
        assert not window.configuration_dialog.isModal()
    finally:
        window.close(); app.processEvents()


def test_evidence_policy_preference_restores(app, isolate_window_project_root):
    from recognition_lab.app.configuration_dialog import EVIDENCE_POLICY_SETTING
    from recognition_lab.execution.evidence import RecordingPolicy

    window = MainWindow()
    try:
        assert not window.app_settings.contains(EVIDENCE_POLICY_SETTING)
        assert window.history_recorder.recognition_evidence_policy is RecordingPolicy.ESSENTIAL
        combo = window.configuration_dialog.evidence_policy
        for policy in RecordingPolicy:
            combo.setCurrentIndex(combo.findData(policy.value))
            assert window.history_recorder.recognition_evidence_policy is policy
            assert combo.currentText() == policy.value.title()
        window.model_controls.batch_size.setValue(7)
        restored = MainWindow()
        try:
            assert restored.configuration_dialog.evidence_policy.currentData() == 'full'
            assert restored.history_recorder.recognition_evidence_policy is RecordingPolicy.FULL
            assert restored.model_controls.batch_size.value() == 7
        finally:
            restored.close()

        window.app_settings.setValue(EVIDENCE_POLICY_SETTING, 'unsupported')
        restored = MainWindow()
        try:
            assert restored.configuration_dialog.evidence_policy.currentData() == 'essential'
            assert restored.history_recorder.recognition_evidence_policy is RecordingPolicy.ESSENTIAL
            assert restored.model_controls.batch_size.value() == 7
        finally:
            restored.close()
    finally:
        window.close()
        app.processEvents()
