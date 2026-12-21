import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QStatusTipEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDockWidget, QTabWidget, QToolButton

from recognition_lab.app.main_window import MainWindow
from recognition_lab.viewer.viewport import ViewportTransform
from tests.integration.test_capture_continuation import initialized, window
from tests.integration.test_recognition_history import prepare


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
        tabs = window.inspector_pages
        assert isinstance(tabs, QTabWidget)
        assert [tabs.tabText(i) for i in range(tabs.count())] == [
            'Properties', 'Numeric CTC', 'Cell', 'Performance', 'History', 'Image']
        assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == ['Image']
        assert tabs.currentWidget() is window.inspector_controller.image_inspector
        assert not window.inspector_controller.image_inspector.empty.isHidden()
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
        action = window.actions['show_overlays']
        assert action.isChecked() and window.show_overlays.isChecked()
        assert not hasattr(window, 'image_sampling')
        assert not hasattr(window, 'sampling_action')
        window.pixel_grid.setChecked(True)
        assert window.toolbar_pixel_grid.isChecked()
        window.toolbar_pixel_grid.setChecked(False)
        assert not window.pixel_grid.isChecked()
    finally:
        window.close()
        app.processEvents()


def test_viewer_toolbar_order_presentation_and_shared_actions(window):
    toolbar = window.viewer_toolbar
    actions = window.actions
    entries = [action for action in toolbar.actions() if not action.isSeparator()]
    assert entries[0] is window.zoom_out
    assert toolbar.widgetForAction(entries[1]) is window.zoom_selector
    overlays = actions['show_overlays']
    grid = window.toolbar_pixel_grid
    minimap = window.minimap_toggle
    focus = actions['focus']
    assert entries[2:] == [
        window.zoom_in, actions['fit'], actions['actual'], grid, minimap, focus,
        window.history_viewer.mode_action,
        actions['geometry_viewer'], actions['select_cells'],
    ]
    assert not window.history_viewer.mode_action.isVisible()

    assert overlays not in toolbar.actions()
    for key, label in (('fit', 'Fit'), ('actual', 'Actual size')):
        button = toolbar.widgetForAction(actions[key])
        assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
        assert button.text() == label
    for action in (grid, minimap, focus):
        button = toolbar.widgetForAction(action)
        assert button.defaultAction() is action
        assert button.toolButtonStyle() == toolbar.toolButtonStyle()
        assert not button.icon().isNull()
    assert grid.toolTip() == 'Show source pixel grid at 800% magnification or greater'
    assert minimap.toolTip() == 'Show minimap when the image is not fully visible'
    assert all(action.isCheckable() for action in (overlays, grid, minimap, focus))

    overlays.trigger()
    assert not window.show_overlays.isChecked() and not window.canvas.overlays_visible
    window.show_overlays.setChecked(True)
    assert overlays.isChecked() and window.canvas.overlays_visible
    window.pixel_grid.setChecked(True)
    assert grid.isChecked()
    grid.trigger()
    assert not window.pixel_grid.isChecked()
    minimap.trigger()
    assert not minimap.isChecked() and not window.canvas.minimap.enabled
    focus.trigger()
    assert focus.isChecked() and window.workspace_controller.focus_active
    actions['exit_focus'].trigger()
    assert not focus.isChecked() and not window.workspace_controller.focus_active


def test_cell_selection_toolbar_tracks_mode_count_and_availability(window):
    bar = window.secondary_viewer_toolbar
    select = window.actions['select_cells']
    update = window.actions['incremental_cells']
    clear = window.actions['clear_refresh_cells']
    assert select in window.viewer_toolbar.actions()
    assert [bar.widgetForAction(control).defaultAction() for control in bar.actions()[:2]] == [update, clear]
    assert update not in window.viewer_toolbar.actions() and clear not in window.viewer_toolbar.actions()
    assert bar.widgetForAction(bar.actions()[2]) is window.refresh_selection_label
    assert window.viewer_layout.indexOf(bar) == window.viewer_layout.indexOf(window.viewer_toolbar) + 1
    assert window.viewer_layout.itemAt(window.viewer_layout.indexOf(bar)).isEmpty()
    assert bar.isHidden() and not select.isEnabled()

    initialized(window)
    state = window.session.selection
    assert select.isEnabled() and window.geometry_viewer_active() and not bar.isHidden()
    select.trigger()
    assert select.isChecked() and not bar.isHidden()
    assert window.refresh_selection_label.text() == '1 selected'

    state.select_refresh_cell(1, 1)
    window.refresh_selection()
    assert window.refresh_selection_label.text() == '2 selected'
    retained = state.refresh_cells
    select.trigger()
    assert bar.isHidden() and state.refresh_cells == retained
    select.trigger()
    assert not bar.isHidden() and window.refresh_selection_label.text() == '2 selected'

    window.capture_in_progress = True
    window.update_action_states()
    assert select.isChecked() and not select.isEnabled() and bar.isHidden()
    assert not update.isEnabled() and not clear.isEnabled()
    window.capture_in_progress = False
    window.update_action_states()
    assert select.isEnabled() and not bar.isHidden()
    assert update.isEnabled() and clear.isEnabled()
    clear.trigger()
    assert window.refresh_selection_label.text() == '0 selected'
    assert not state.refresh_cells and not bar.isHidden()
    assert not update.isEnabled() and not clear.isEnabled()


def test_viewer_controls_share_descriptions_with_the_status_bar(window):
    actions = window.actions
    primary = window.viewer_toolbar
    secondary = window.secondary_viewer_toolbar
    primary_actions = [window.zoom_out, window.zoom_in, window.toolbar_pixel_grid, window.minimap_toggle]
    primary_actions.extend(actions[key] for key in ('fit', 'actual', 'focus', 'geometry_viewer', 'select_cells'))
    secondary_actions = [*window.geometry_evidence_actions.values(),
                         *window.geometry_presentation_actions.values(), window.dim_background]
    prediction_actions = list(window.prediction_view_actions.values())
    buttons = [primary.widgetForAction(action) for action in primary_actions]
    buttons.extend(secondary.widgetForAction(action) for action in secondary_actions)
    buttons.extend(window.prediction_viewer_toolbar.widgetForAction(action) for action in prediction_actions)
    buttons.extend(secondary.widgetForAction(control) for control in window.cell_tool_controls[:2])
    for button in buttons:
        action = button.defaultAction()
        tip = action.statusTip()
        shortcut = action.shortcut().toString(QKeySequence.SequenceFormat.NativeText)
        assert tip and tip != action.text()
        assert button.statusTip() == tip
        assert button.toolTip() == action.toolTip() == (f'{tip} ({shortcut})' if shortcut else tip)

    assert window.zoom_selector.statusTip() == window.zoom_selector.toolTip() != ''

    for action in (window.toolbar_pixel_grid, window.minimap_toggle, actions['focus']):
        button = primary.widgetForAction(action)
        assert action.showStatusText(button)
        assert window.statusBar().currentMessage() == button.statusTip()
        QApplication.sendEvent(button, QStatusTipEvent(''))
        assert window.statusBar().currentMessage() == ''


def test_viewer_toolbar_styles_only_text_buttons_and_preserves_evidence_checks(window):
    primary = window.viewer_toolbar
    secondary = window.secondary_viewer_toolbar
    evidence = window.geometry_evidence_actions
    presentation = window.geometry_presentation_actions
    text_actions = {
        primary: [window.actions[key] for key in ('fit', 'actual', 'geometry_viewer', 'select_cells')],
        secondary: [*evidence.values(), *presentation.values(), window.dim_background],
        window.prediction_viewer_toolbar: list(window.prediction_view_actions.values()),
    }
    for bar, actions in text_actions.items():
        for action in actions:
            button = bar.widgetForAction(action)
            assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
            assert button.property('viewerTextButton')
            assert not button.styleSheet()
    for action in (window.zoom_out, window.zoom_in, window.toolbar_pixel_grid,
                   window.minimap_toggle, window.actions['focus']):
        assert not primary.widgetForAction(action).property('viewerTextButton')
        assert not primary.widgetForAction(action).styleSheet()

    for first, second in ((evidence['Source image'], evidence['Model input']),
                          (presentation['In context'], presentation['Isolated'])):
        first_button = secondary.widgetForAction(first)
        second_button = secondary.widgetForAction(second)
        assert first.isChecked() and first_button.isChecked()
        assert not second.isChecked() and not second_button.isChecked()
        second.setChecked(True)
        assert not first.isChecked() and not first_button.isChecked()
        assert second.isChecked() and second_button.isChecked()
        second.setEnabled(False)
        assert not second_button.isEnabled() and second_button.isChecked()
        first.setChecked(True)
        assert first.isChecked() and first_button.isChecked()
        assert not second.isChecked() and not second_button.isChecked()


def test_cell_selection_toolbar_restores_live_mode_after_history(app, window, tmp_path):
    cell_model = window.pipeline.cell
    window.pipeline.cell = None
    _, context = prepare(window, tmp_path)
    window.pipeline.cell = cell_model
    initialized(window)
    select = window.actions['select_cells']
    select.trigger()
    state = window.session.selection
    retained = state.refresh_cells
    assert not window.secondary_viewer_toolbar.isHidden()
    window.show()
    app.processEvents()
    transform = ViewportTransform(2, 17, 23)
    window.canvas.set_transform(transform)

    assert window.history_panel.select_record(context.id)
    assert window.history_viewer.active
    assert select.isChecked() and not select.isEnabled()
    assert window.secondary_viewer_toolbar.isHidden()
    assert not window.actions['incremental_cells'].isEnabled()
    assert not window.actions['clear_refresh_cells'].isEnabled()

    app.processEvents()
    window.history_panel.return_to_live()
    app.processEvents()
    assert window.canvas.transform == transform
    assert not window.history_viewer.active
    assert select.isChecked() and select.isEnabled()
    assert not window.secondary_viewer_toolbar.isHidden()
    assert state.refresh_cells == retained
    assert window.refresh_selection_label.text() == '1 selected'
    assert window.actions['incremental_cells'].isEnabled()
    assert window.actions['clear_refresh_cells'].isEnabled()


def test_actual_size_button_reuses_action_and_refreshes_percentage(window):
    selector = window.zoom_selector
    actual = window.actions['actual']
    button = window.viewer_toolbar.widgetForAction(actual)
    assert button.defaultAction() is actual
    assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
    assert button.text() == 'Actual size'
    assert button.toolTip() == actual.toolTip() == 'View the image at actual size (1)'
    assert not actual.icon().isNull()
    assert all(selector.itemText(i).endswith('%') for i in range(selector.count()))
    assert actual.shortcut().toString() == '1'
    assert actual in window.canvas.actions()
    actual.setEnabled(False)
    assert not button.isEnabled()
    actual.setEnabled(True)
    assert button.isEnabled()

    window.canvas.set_magnification(4)
    actual.trigger()
    assert window.canvas.magnification() == pytest.approx(1)
    assert selector.currentText() == '100%'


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
        ('properties', inspector.inspect.parentWidget()),
        ('cell', inspector.cell_inspector),
        ('image', inspector.image_inspector),
    )
    assert tabs.currentWidget() is inspector.cell_inspector
    assert [tabs.widget(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == [
        page for _, page in pages]
    bar = tabs.tabBar()
    transform = window.canvas.transform
    layers = window.layers()
    scope = window.visualization_state.scope
    for _, page in pages:
        index = tabs.indexOf(page)
        QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(index).center())
        window.refresh_selection()
        assert tabs.currentWidget() is page and page.isVisible()
        assert (state.selected, state.selected_cell, state.refresh_cells) == selected
        assert (window.canvas.transform, window.layers(), window.visualization_state.scope) == (
            transform, layers, scope)

    # Programmatic navigation still targets the same widget after tab reordering.
    bar.moveTab(0, tabs.count() - 1)
    for mode, page in reversed(pages):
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

    window.actions['show_solver'].trigger()
    state.select_cell(0, 0)
    window.refresh_selection()
    assert tabs.currentWidget() is inspector.cell_inspector
    state.clear_selected_cell()
    window.refresh_selection()
    assert tabs.currentWidget() is inspector.inspect.parentWidget()
    assert not tabs.isTabVisible(tabs.indexOf(inspector.cell_inspector))
    assert window.inspection_tabs.currentWidget() is window.solver_panel


def test_geometry_evidence_uses_properties_and_image_without_revealing_inspector(window):
    from tests.support.observations import example, nodes

    result, _, _ = example()
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    groups = nodes(state.snapshot)
    tabs = window.inspector_pages
    inspector = window.inspector_controller
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    for identity, heading in (
        (state.snapshot.geometry_id(0), 'Compact geometry'),
        (groups['preliminary'].children[0].id, 'Preliminary trial'),
        (groups['observations'].children[0].id, 'Boundary-search observation'),
    ):
        tabs.setCurrentWidget(inspector.image_inspector)
        state.select(identity)
        window.result_tree_controller.sync_selection()
        window.refresh_selection()
        assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == ['Properties', 'Image']
        assert tabs.currentWidget() is inspector.inspect.parentWidget()
        assert inspector.inspect.topLevelItem(0).text(0) == heading
        assert window.inspection_tabs.currentWidget() is window.solver_panel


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
