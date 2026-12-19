import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QTabWidget, QToolButton

from recognition_lab.app.main_window import MainWindow
from tests.integration.test_capture_continuation import initialized, window


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_initial_window_structure_and_shared_actions(monkeypatch):
    app = QApplication.instance() or QApplication([])
    writes = []
    monkeypatch.setattr('recognition_lab.models.configuration_controller.ModelConfigurationController.save_model_configuration', lambda self, *args: writes.append(True))
    window = MainWindow()
    try:
        assert not writes
        assert window.workspace.count() == 2
        assert window.workspace.currentWidget() is not window.viewer_container
        assert window.canvas.parent() is window.viewer_container
        assert [window.inspection_tabs.tabText(i) for i in range(window.inspection_tabs.count())] == [
            'Inspector', 'Layers', 'Solver']
        for dock, name, area in (
            (window.explorer_dock, 'explorerDock', Qt.DockWidgetArea.LeftDockWidgetArea),
            (window.inspection_dock, 'inspectionDock', Qt.DockWidgetArea.RightDockWidgetArea),
            (window.diagnostics_dock, 'diagnosticsDock', Qt.DockWidgetArea.BottomDockWidgetArea),
        ):
            assert dock.objectName() == name and window.dockWidgetArea(dock) == area
        assert set(window.findChildren(QDockWidget, options=Qt.FindChildOption.FindDirectChildrenOnly)) == {
            window.explorer_dock, window.inspection_dock, window.diagnostics_dock}
        assert window.inspection_dock.windowTitle() == 'Inspection'
        view_menu = window.menuBar().actions()[1].menu()
        assert [action.text() for action in view_menu.actions() if action.isCheckable()
                and action in [dock.toggleViewAction() for dock in window.workspace_controller.docks]] == [
            'Explorer', 'Inspection', 'Diagnostics']
        file_menu = window.menuBar().actions()[0].menu()
        assert window.actions['open_image'] in file_menu.actions()
        assert window.actions['open_image'] in window.bar.actions()
        welcome_buttons = window.workspace.currentWidget().findChildren(QToolButton)
        assert any(button.defaultAction() is window.actions['open_image'] for button in welcome_buttons)
        assert window.open_folder_empty.defaultAction() is window.actions['open_folder']
        assert window.actions['fit'] in window.viewer_toolbar.actions()
        assert not window.actions['yolo'].isEnabled() and not window.actions['geometry'].isEnabled()
        assert window.statusBar().currentMessage() == 'Ready'
        assert window.image_status.text() == 'Image: —'
        assert not window._startup_load_scheduled and not window._startup_load_timer.isActive()
        boundaries = window.layer_widgets['boundaries']
        grid = window.actions['grid']
        grid.setEnabled(True)
        original = boundaries.isChecked()
        grid.trigger()
        assert boundaries.isChecked() == grid.isChecked() != original
        boundaries.setChecked(original)
        assert grid.isChecked() == original
        assert not hasattr(window, 'image_sampling')
        assert not hasattr(window, 'sampling_action')
        window.pixel_grid.setChecked(True)
        assert window.toolbar_pixel_grid.isChecked()
        window.toolbar_pixel_grid.setChecked(False)
        assert not window.pixel_grid.isChecked()
    finally:
        window.close()
        app.processEvents()


def test_monitor_selection_and_offscreen_capture(app, widget_parent):
    from recognition_lab.capture.screen import capture_frame
    from recognition_lab.recognition.results import DesktopMapping

    assert app.platformName() == 'offscreen'
    window = MainWindow()
    try:
        assert window.backend.currentText() == 'MSS'
        assert window.monitor.count() == 1
        assert window.monitor.currentData() == dict(left=0, top=0, width=1280, height=800)

        window.backend.setCurrentText('Qt')
        screen = window.monitor.currentData()
        assert screen is app.primaryScreen()
        widget_parent.setGeometry(10, 10, 50, 50)
        widget_parent.setStyleSheet('background: #125699')
        widget_parent.show()
        app.processEvents()
        frame = capture_frame('Qt', screen, (15, 15, 12, 14))
        assert frame.mapping == DesktopMapping(15, 15, 12, 14, 12, 14)
        assert frame.size == (12, 14)
        assert tuple(frame.image[5, 5]) == (18, 86, 153)
    finally:
        window.close()


def test_inspector_tabs_reuse_pages_and_support_manual_and_programmatic_navigation(app, window):
    initialized(window)
    state = window.session.selection
    selected = state.selected, state.selected_cell, state.refresh_cells
    window.show()
    window.resizeDocks([window.inspection_dock], [650], Qt.Orientation.Horizontal)
    app.processEvents()
    tabs = window.inspector_pages
    inspector = window.inspector_controller
    pages = (
        ('properties', 'Properties', inspector.inspect.parentWidget()),
        ('numeric_ctc', 'Numeric CTC', inspector.numeric_diagnostics),
        ('cell', 'Cell', inspector.cell_inspector),
        ('performance', 'Performance', window.performance_panel.inspector),
        ('history', 'History', window.history_inspector),
        ('image', 'Image', inspector.image_inspector),
    )
    assert isinstance(tabs, QTabWidget)
    assert tabs.count() == len(pages)
    assert tabs.currentWidget() is pages[0][2]
    bar = tabs.tabBar()
    for index, (_, label, page) in enumerate(pages):
        assert tabs.tabText(index) == label and tabs.isTabVisible(index)
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(index).center())
        assert tabs.currentWidget() is page and page.isVisible()
        assert (state.selected, state.selected_cell, state.refresh_cells) == selected

    # Programmatic navigation still targets the same widget after tab reordering.
    bar.moveTab(0, tabs.count() - 1)
    for mode, _, page in reversed(pages):
        window.actions['show_layers'].trigger()
        assert window.inspection_tabs.currentWidget() is window.layers_panel
        window.select_inspector_page(mode)
        assert window.inspection_tabs.currentWidget() is window.inspector_panel
        assert tabs.currentWidget() is page
        window.actions['show_solver'].trigger()
        assert window.inspection_tabs.currentWidget() is window.solver_panel
        window.actions['show_inspector'].trigger()
        assert tabs.currentWidget() is page
        assert (state.selected, state.selected_cell, state.refresh_cells) == selected


def test_dock_page_content_margins_are_compact_and_non_cumulative(app):
    window = MainWindow()
    try:
        def margins(widget):
            value = widget.layout().contentsMargins()
            return value.left(), value.top(), value.right(), value.bottom()

        compact = (4, 4, 4, 4)
        assert margins(window.performance_panel.explorer) == compact
        assert margins(window.explorer_tabs.widget(0)) == compact
        assert margins(window.history_panel) == compact
        assert margins(window.inspector_panel) == compact
        assert margins(window.layers_panel) == compact
        assert margins(window.solver_dashboard) == compact

        # Inspector subpages sit inside the 4 px Inspector page without an
        # additional default Qt layout inset.
        assert margins(window.inspector_controller.inspect.parentWidget()) == (0, 0, 0, 0)
        assert margins(window.performance_panel.inspector) == (0, 0, 0, 0)
        assert margins(window.history_inspector) == (0, 0, 0, 0)
        assert margins(window.inspector_controller.numeric_diagnostics) == (0, 0, 0, 0)
        assert margins(window.inspector_controller.image_inspector) == (0, 0, 0, 0)
        assert margins(window.inspector_controller.cell_inspector) == (0, 0, 0, 0)
        assert margins(window.inspector_controller.cell_inspector.content.parentWidget()) == compact
    finally:
        window.close()
        app.processEvents()


def test_configuration_dialog_reuses_controls_and_shared_action(app):
    window = MainWindow()
    try:
        window.show()
        action = window.actions['configuration']
        models_menu = next(action.menu() for action in window.menuBar().actions() if action.text() == 'Models')
        assert action in models_menu.actions() and action in window.bar.actions()
        assert window.actions['preferences'] is not action
        dialog, controls = window.configuration_dialog, window.model_controls
        assert dialog.parent() is window and dialog.windowTitle() == 'Run Configuration'
        assert not dialog.isModal()
        assert [dialog.categories.item(i).text() for i in range(dialog.categories.count())] == [
            'Capture', 'Recognition', 'Validation', 'Solver', 'Gameplay', 'History', 'Performance']
        action.trigger()
        assert dialog.isVisible()
        controls.imgsz.setValue(640)
        window.backend.setCurrentText('Qt')
        dialog.close()
        assert not dialog.isVisible()
        action.trigger()
        assert window.configuration_dialog is dialog and window.model_controls is controls
        assert controls.imgsz.value() == 640 and window.backend.currentText() == 'Qt'
        assert dialog.isVisible()
        window.close()
        assert not dialog.isVisible()
    finally:
        window.close()
        app.processEvents()
