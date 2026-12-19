import pytest
from PySide6.QtCore import QByteArray, QSettings, Qt
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow, QStyle, QStyleOptionDockWidget, QTabWidget

from recognition_lab.app.main_window import MainWindow


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    try:
        yield window
    finally:
        window.close()
        app.processEvents()


def assert_default_layout(window):
    assert window.isDockNestingEnabled()
    assert window.corner(Qt.Corner.BottomLeftCorner) == Qt.DockWidgetArea.BottomDockWidgetArea
    assert window.corner(Qt.Corner.BottomRightCorner) == Qt.DockWidgetArea.BottomDockWidgetArea
    assert window.bar.objectName() == 'mainToolbar'
    assert window.toolBarArea(window.bar) == Qt.ToolBarArea.TopToolBarArea
    assert window.bar.isVisible()
    for dock, area in ((window.explorer_dock, Qt.DockWidgetArea.LeftDockWidgetArea),
                       (window.inspection_dock, Qt.DockWidgetArea.RightDockWidgetArea),
                       (window.diagnostics_dock, Qt.DockWidgetArea.BottomDockWidgetArea)):
        assert not dock.isFloating() and dock.isVisible()
        assert window.dockWidgetArea(dock) == area

    dock, tabs = window.inspection_dock, window.inspection_tabs
    assert isinstance(tabs, QTabWidget)
    assert dock.widget().layout().itemAt(1).widget() is tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ['Inspector', 'Layers', 'Solver']
    assert tabs.currentWidget() is window.inspector_panel
    assert not window.tabifiedDockWidgets(dock)
    assert dock.titleBarWidget() is None
    option = QStyleOptionDockWidget()
    dock.initStyleOption(option)
    title = dock.style().subElementRect(QStyle.SubElement.SE_DockWidgetTitleBarText, option, dock)
    assert not title.isEmpty()
    assert title.bottom() < tabs.tabBar().mapTo(dock, tabs.tabBar().rect().topLeft()).y()

    # Both side docks sit above the full-width bottom dock.
    bottom = window.diagnostics_dock.geometry()
    left = window.explorer_dock.geometry()
    right = window.inspection_dock.geometry()
    assert bottom.left() <= left.left()
    assert bottom.right() >= right.right()
    assert bottom.top() > max(left.bottom(), right.bottom())


def test_default_sizing_before_toolbar_and_on_reset(monkeypatch):
    app = QApplication.instance() or QApplication([])
    calls = []
    resize = MainWindow.resizeDocks
    def record(window, docks, sizes, orientation):
        calls.append(([dock.objectName() for dock in docks], sizes, orientation, hasattr(window, 'bar')))
        resize(window, docks, sizes, orientation)
    monkeypatch.setattr(MainWindow, 'resizeDocks', record)
    window = MainWindow()
    try:
        window.show()
        app.processEvents()
        assert_default_layout(window)
        window.diagnostics_dock.setFloating(True)
        window.bar.hide()
        window.actions['reset_layout'].trigger()
        app.processEvents()
        assert_default_layout(window)
        assert calls == [
            (['explorerDock', 'inspectionDock'], [250, 320], Qt.Orientation.Horizontal, False),
            (['diagnosticsDock'], [125], Qt.Orientation.Vertical, False),
            (['explorerDock', 'inspectionDock'], [250, 320], Qt.Orientation.Horizontal, True),
            (['diagnosticsDock'], [125], Qt.Orientation.Vertical, True),
        ]
        window.resizeDocks([window.diagnostics_dock], [100], Qt.Orientation.Vertical)
        app.processEvents()
        assert window.diagnostics_dock.height() == 100
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('restore', [True, False])
def test_startup_restoration_uses_preference(window, restore):
    window.explorer_dock.hide()
    window.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, window.inspection_dock)
    window.inspection_dock.hide()
    window.inspection_tabs.setCurrentWidget(window.layers_panel)
    window.app_settings.setValue('preferences/restore_workspace', restore)
    window.workspace_controller.save_workspace()
    other = MainWindow()
    try:
        other.show()
        QApplication.processEvents()
        assert other.explorer_dock.isHidden() == restore
        assert other.inspection_dock.isHidden() == restore
        assert other.inspection_tabs.currentWidget() is (other.layers_panel if restore else other.inspector_panel)
        area = Qt.DockWidgetArea.LeftDockWidgetArea if restore else Qt.DockWidgetArea.RightDockWidgetArea
        assert other.dockWidgetArea(other.inspection_dock) == area
    finally:
        other.close()


def test_legacy_workspace_corners_are_migrated_without_reset(window):
    window.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.LeftDockWidgetArea)
    window.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
    window.bar.hide()
    QApplication.processEvents()
    window.workspace_controller.save_workspace()
    other = MainWindow()
    try:
        other.show()
        QApplication.processEvents()
        assert other.bar.isHidden()  # Preserve the saved layout rather than resetting it.
        other.bar.show()
        QApplication.processEvents()
        assert_default_layout(other)
    finally:
        other.close()


@pytest.mark.parametrize('bad_state', [QByteArray(b'invalid'), 'wrong type'])
def test_invalid_saved_layout_resets_docks_and_toolbar(window, bad_state):
    window.explorer_dock.hide()
    window.inspection_dock.setFloating(True)
    window.addToolBar(Qt.ToolBarArea.BottomToolBarArea, window.bar)
    window.app_settings.setValue('workspace/geometry', 'wrong type')
    window.app_settings.setValue('workspace/state', bad_state)
    window.workspace_controller.restore_workspace()
    QApplication.processEvents()
    assert_default_layout(window)


@pytest.mark.parametrize('exit_action', ['focus', 'exit_focus', 'reset_layout', 'failed_restore'])
def test_focus_preserves_layout_and_dock_actions(window, monkeypatch, exit_action):
    controller = window.workspace_controller
    docks = (window.explorer_dock, window.inspection_dock, window.diagnostics_dock)
    window.inspection_dock.toggleViewAction().setEnabled(False)
    window.explorer_dock.hide()
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    window.inspection_dock.setFloating(True)
    window.diagnostics_dock.setFloating(True)
    window.bar.hide()
    QApplication.processEvents()
    focus = window.actions['focus']
    focus.trigger()
    QApplication.processEvents()
    assert controller.focus_active and focus.isChecked()
    assert window.actions['exit_focus'].isEnabled() and window.bar.isVisible()
    assert all(dock.isHidden() and not dock.toggleViewAction().isEnabled() for dock in docks)
    assert all(not window.actions[key].isEnabled() for key in ('show_inspector', 'show_layers', 'show_solver'))
    window.inspection_tabs.setCurrentWidget(window.layers_panel)
    if exit_action == 'failed_restore':
        monkeypatch.setattr(window, 'restoreState', lambda state, version: False)
        window.actions['exit_focus'].trigger()
    else:
        window.actions[exit_action].trigger()
    QApplication.processEvents()
    assert not controller.focus_active and not focus.isChecked()
    assert not window.actions['exit_focus'].isEnabled()
    assert [dock.toggleViewAction().isEnabled() for dock in docks] == [True, False, True]
    if exit_action in ('reset_layout', 'failed_restore'):
        assert_default_layout(window)
    else:
        assert window.explorer_dock.isHidden() and window.inspection_dock.isVisible()
        assert window.inspection_dock.isFloating()
        assert window.inspection_tabs.currentWidget() is window.solver_panel
        assert window.diagnostics_dock.isFloating() and window.diagnostics_dock.isVisible()
        assert window.bar.isHidden()


def test_close_while_focused_saves_normal_layout_and_actual_geometry():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        window.show()
        window.explorer_dock.hide()
        app.processEvents()
        window.inspection_tabs.setCurrentWidget(window.layers_panel)
        normal = window.saveState(3)
        window.actions['focus'].trigger()
        window.inspection_tabs.setCurrentWidget(window.solver_panel)
        window.resize(1100, 700)
        app.processEvents()
        geometry = window.saveGeometry()
        assert window.saveState(3) != normal
        assert window.close()
        settings = QSettings(window.app_settings.fileName(), QSettings.Format.IniFormat)
        assert settings.value('workspace/geometry') == geometry
        assert settings.value('workspace/state') == normal
        restored = MainWindow()
        try:
            restored.show()
            app.processEvents()
            assert not restored.workspace_controller.focus_active
            assert restored.inspection_tabs.currentWidget() is restored.layers_panel
            assert restored.explorer_dock.isHidden()
            assert restored.inspection_dock.isVisible() and restored.diagnostics_dock.isVisible()
        finally:
            restored.close()
    finally:
        if window.isVisible():
            window.close()
        app.processEvents()


def test_previous_dock_format_restores_geometry_and_uses_new_default_layout(window):
    previous = QMainWindow()
    for name in ('inspectorDock', 'layersDock', 'solverDock'):
        dock = QDockWidget(previous)
        dock.setObjectName(name)
        previous.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
    previous.setGeometry(20, 20, 700, 600)
    window.app_settings.setValue('workspace/geometry', previous.saveGeometry())
    window.app_settings.setValue('workspace/state', previous.saveState(2))
    window.inspection_tabs.setCurrentWidget(window.solver_panel)

    window.workspace_controller.restore_workspace()
    QApplication.processEvents()
    assert window.height() == previous.height()
    assert_default_layout(window)
