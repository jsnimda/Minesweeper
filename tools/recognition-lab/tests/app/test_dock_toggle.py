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


@pytest.mark.parametrize('name', ['explorer', 'inspector', 'layers', 'solver', 'diagnostics'])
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


def test_programmatic_changes_and_view_action(window):
    dock = window.explorer_dock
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
    dock = window.layers_dock
    dock.raise_()
    dock.setFloating(True)
    window.workspace_controller.save_workspace()
    other = MainWindow()
    try:
        other.show()
        QApplication.processEvents()
        restored = other.layers_dock
        assert restored.isFloating()
        assert not return_button(restored).isHidden()
        return_button(restored).click()
        QApplication.processEvents()
        assert not restored.isFloating()
        assert other.dockWidgetArea(restored) == Qt.DockWidgetArea.RightDockWidgetArea
        assert set(other.tabifiedDockWidgets(restored)) == {other.inspector_dock, other.solver_dock}
        restored.setFloating(True)
        other.actions['reset_layout'].trigger()
        QApplication.processEvents()
        assert not restored.isFloating()
        assert return_button(restored).isHidden()
        assert set(other.tabifiedDockWidgets(restored)) == {other.inspector_dock, other.solver_dock}
    finally:
        other.close()
