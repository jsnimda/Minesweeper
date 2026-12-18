import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QPushButton, QScrollArea

from recognition_lab.app import main_window as ui


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_diagnostics_dock_shrinks_and_pages_remain_accessible(monkeypatch, tmp_path):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(ui, 'PROJECT_ROOT', tmp_path)
    window = ui.MainWindow()
    try:
        window.resize(1200, 800)
        window.show()
        app.processEvents()
        dock = window.diagnostics_dock
        tabs = window.diagnostics_panel
        window.resizeDocks([dock], [100], Qt.Orientation.Vertical)
        app.processEvents()
        assert dock.height() <= 125
        assert dock.minimumSizeHint().height() <= 125

        for index in range(tabs.count()):
            tabs.setCurrentIndex(index)
            app.processEvents()
            assert dock.height() <= 125
            page = tabs.widget(index)
            if page in (window.diagnostics_panel.diagnostics, window.diagnostics_panel.performance):
                assert page.viewport().height() > 0
                continue
            if page is window.history_timeline.panel:
                assert not tabs.isTabEnabled(index)
                continue
            if page is window.diagnostics_panel.timeline:
                assert page.canvas.viewport().height() > 0
                continue
            assert isinstance(page, QScrollArea)
            assert page.verticalScrollBar().maximum() > 0
            if tabs.tabText(index) == 'Phase / FFT':
                targets = [window.diagnostics_panel.phase_panel.inspect, window.diagnostics_panel.phase_panel.phase,
                           window.diagnostics_panel.phase_panel.support, window.diagnostics_panel.phase_panel.spectrum,
                           window.diagnostics_panel.phase_panel.details]
                assert all(plot.minimumHeight() == 170 for plot in targets[1:4])
            elif tabs.tabText(index) == 'Boundaries':
                targets = [window.diagnostics_panel.boundary_panel.inspect, window.diagnostics_panel.boundary_panel.chain,
                           window.diagnostics_panel.boundary_panel.response, window.diagnostics_panel.boundary_panel.counts,
                           window.diagnostics_panel.boundary_panel.details]
                assert all(plot.minimumHeight() == 170 for plot in targets[2:4])
            else:
                targets = [window.diagnostics_panel.log_view, *page.widget().findChildren(QPushButton)]
                assert len(targets) == 3
            for target in targets:
                page.ensureWidgetVisible(target, 0, 0)
                app.processEvents()
                position = target.mapTo(page.viewport(), target.rect().topLeft())
                assert position.y() < page.viewport().height()
                assert position.y() + target.height() > 0

        window.workspace_controller.save_workspace()
        state = window.app_settings.value('workspace/state')
        dock.setFloating(True)
        app.processEvents()
        assert dock.isFloating()
        assert window.restoreState(state, 2)
        app.processEvents()
        assert not dock.isFloating()
        window.workspace_controller.reset_layout()
        app.processEvents()
        assert not dock.isFloating()
        assert window.dockWidgetArea(dock) == Qt.DockWidgetArea.BottomDockWidgetArea
        assert dock.height() <= 125
    finally:
        window.close()
        app.processEvents()
