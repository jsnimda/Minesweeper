import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QToolButton

from recognition_lab.app.main_window import MainWindow


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def window():
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.processEvents()


def return_button(dock):
    return dock.widget().findChild(QToolButton, 'returnToDockButton')


@pytest.mark.parametrize('name', ['explorer', 'inspection', 'diagnostics'])
def test_return_to_previous_location_preserves_panel(window, name):
    dock = getattr(window, f'{name}_dock')
    dock.raise_()
    QApplication.processEvents()
    content = dock.widget()
    panel = content.layout().itemAt(1).widget()
    area = window.dockWidgetArea(dock)
    tabs = set(window.tabifiedDockWidgets(dock))
    button = return_button(dock)
    assert dock.titleBarWidget() is None
    assert button.isHidden()
    dock.setFloating(True)
    QApplication.processEvents()
    assert dock.isFloating() and button.isVisible()
    assert dock.widget() is content and content.layout().itemAt(1).widget() is panel
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert not dock.isFloating() and button.isHidden()
    assert dock.widget() is content and content.layout().itemAt(1).widget() is panel
    assert window.dockWidgetArea(dock) == area
    assert set(window.tabifiedDockWidgets(dock)) == tabs


@pytest.mark.parametrize('name', ['explorer', 'inspection', 'diagnostics'])
def test_programmatic_changes_and_view_action(window, name):
    dock = getattr(window, f'{name}_dock')
    button = return_button(dock)
    dock.setFloating(True)
    assert not button.isHidden()
    dock.setFloating(False)
    assert button.isHidden()
    dock.close()
    assert dock.isHidden()
    dock.toggleViewAction().trigger()
    assert not dock.isHidden()


def test_workspace_restore_and_reset(window):
    dock = window.inspection_dock
    window.inspection_tabs.setCurrentWidget(window.layers_panel)
    dock.setFloating(True)
    window.workspace_controller.save_workspace()
    other = MainWindow()
    try:
        other.show()
        QApplication.processEvents()
        restored = other.inspection_dock
        assert restored.isFloating()
        assert other.inspection_tabs.currentWidget() is other.layers_panel
        assert not return_button(restored).isHidden()
        return_button(restored).click()
        QApplication.processEvents()
        assert not restored.isFloating()
        assert other.dockWidgetArea(restored) == Qt.DockWidgetArea.RightDockWidgetArea
        assert not other.tabifiedDockWidgets(restored)
        restored.setFloating(True)
        other.actions['reset_layout'].trigger()
        QApplication.processEvents()
        assert not restored.isFloating()
        assert return_button(restored).isHidden()
        assert other.inspection_tabs.currentWidget() is other.inspector_panel
    finally:
        other.close()


@pytest.mark.parametrize('key', ['inspector', 'layers', 'solver'])
def test_view_panel_actions_reopen_inspection_and_select_tab(window, key):
    tabs = window.inspection_tabs
    panel = getattr(window, f'{key}_panel')
    tabs.setCurrentIndex((tabs.indexOf(panel) + 1) % tabs.count())
    dock = window.inspection_dock
    dock.close()
    action = window.actions[f'show_{key}']
    view_menu = window.menuBar().actions()[1].menu()
    assert action in view_menu.actions() and not action.isCheckable()
    action.trigger()
    assert dock.isVisible() and dock.toggleViewAction().isChecked()
    assert tabs.currentWidget() is panel and panel.isVisible()
    action.trigger()
    assert dock.isVisible()
    dock.toggleViewAction().trigger()
    assert dock.isHidden()
    dock.toggleViewAction().trigger()
    assert dock.isVisible() and tabs.currentWidget() is panel
