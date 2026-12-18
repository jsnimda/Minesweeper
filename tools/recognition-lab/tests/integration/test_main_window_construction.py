import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QToolButton

from recognition_lab.app.main_window import MainWindow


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
        assert [window.inspector_selector.itemText(i) for i in range(window.inspector_selector.count())] == [
            'Inspect', 'Numeric CTC', 'Cell Inspector', 'Image Inspector', 'Performance', 'History preview']
        for dock, name, area in (
            (window.explorer_dock, 'explorerDock', Qt.DockWidgetArea.LeftDockWidgetArea),
            (window.inspector_dock, 'inspectorDock', Qt.DockWidgetArea.RightDockWidgetArea),
            (window.layers_dock, 'layersDock', Qt.DockWidgetArea.RightDockWidgetArea),
            (window.solver_dock, 'solverDock', Qt.DockWidgetArea.RightDockWidgetArea),
            (window.diagnostics_dock, 'diagnosticsDock', Qt.DockWidgetArea.BottomDockWidgetArea),
        ):
            assert dock.objectName() == name and window.dockWidgetArea(dock) == area
        assert set(window.tabifiedDockWidgets(window.inspector_dock)) == {window.layers_dock, window.solver_dock}
        view_menu = window.menuBar().actions()[1].menu()
        assert window.layers_dock.toggleViewAction() in view_menu.actions()
        assert window.solver_dock.toggleViewAction() in view_menu.actions()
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
        window.image_sampling.setCurrentIndex(1)
        assert window.sampling_bilinear.isChecked() and window.sampling_action.text() == 'Bilinear'
        window.sampling_nearest.trigger()
        assert window.image_sampling.currentData() == 'nearest'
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


def test_inspector_dropdown_and_pages_stay_synchronized(app):
    window = MainWindow()
    try:
        selector, pages = window.inspector_selector, window.inspector_pages
        assert selector.count() == pages.count() == 6
        assert selector.currentIndex() == pages.currentIndex() == 0
        for index in range(selector.count()):
            selector.setCurrentIndex(index)
            assert pages.currentIndex() == index
            assert pages.currentWidget() is pages.widget(index)
        for index in reversed(range(pages.count())):
            pages.setCurrentWidget(pages.widget(index))
            assert selector.currentIndex() == index
            assert selector.currentText() == selector.itemText(index)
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
        assert dialog.parent() is window and dialog.windowTitle() == 'Configuration'
        assert not dialog.isModal()
        assert [dialog.categories.item(i).text() for i in range(dialog.categories.count())] == [
            'General', 'Capture', 'Recognition', 'Validation', 'Solver', 'Gameplay', 'History', 'Performance']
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
