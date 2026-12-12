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
        assert [window.inspector_tabs.tabText(i) for i in range(window.inspector_tabs.count())] == [
            'Inspect', 'Numeric CTC', 'Cell Inspector', 'Layers', 'Settings']
        for dock, name, area in (
            (window.explorer_dock, 'explorerDock', Qt.DockWidgetArea.LeftDockWidgetArea),
            (window.inspector_dock, 'inspectorDock', Qt.DockWidgetArea.RightDockWidgetArea),
            (window.diagnostics_dock, 'diagnosticsDock', Qt.DockWidgetArea.BottomDockWidgetArea),
        ):
            assert dock.objectName() == name and window.dockWidgetArea(dock) == area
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
