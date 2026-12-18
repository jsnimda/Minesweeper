"""Offscreen coverage of the isolated history preview."""
import numpy as np
from PySide6.QtCore import Qt

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.inspection.history_panel import HistoryPanel
from tests.support.qt import delete_widget


def test_preview_hierarchy_filter_selection_and_live(app):
    panel = HistoryPanel()
    try:
        session = panel.tree.topLevelItem(0)
        assert session.text(0) == 'Session S-001'
        assert session.childCount() == 5
        first, second, play, refresh, timed = [session.child(i) for i in range(5)]
        assert 'IMG-001' in first.toolTip(0) and 'IMG-001' in second.toolTip(0)
        iteration = play.child(0)
        iteration.setExpanded(True)
        assert iteration.isExpanded() and iteration.childCount() == 4
        assert 'Intermediate capture' in iteration.child(1).toolTip(0)
        assert 'Final capture' in iteration.child(3).toolTip(0)
        assert timed.childCount() == 2
        assert 'Rejected observation' in refresh.child(2).toolTip(0)
        assert {'Completed', 'Failed', 'Cancelled'} <= {
            session.child(i).data(0, Qt.ItemDataRole.UserRole).split(' · ')[0]
            for i in range(session.childCount())}
        panel.tree.setCurrentItem(iteration.child(1))
        assert 'Intermediate capture' in panel.summary.text()
        panel.filter.setCurrentText('Recognition')
        assert play.isHidden() and not first.isHidden()
        assert panel.tree.currentItem() is None and 'Live view' in panel.summary.text()
        panel.filter.setCurrentText('Gameplay')
        assert first.isHidden() and not play.isHidden()
        panel.tree.setCurrentItem(timed)
        panel.live_button.click()
        assert panel.tree.currentItem() is None and 'Live view' in panel.summary.text()
        panel.filter.setCurrentText('All')
        assert all(not session.child(i).isHidden() for i in range(session.childCount()))
    finally:
        delete_widget(panel)


def test_history_tab_does_not_touch_live_state(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((20, 20, 3), dtype=np.uint8), None, 'live'))
        frame = window.session.frame
        result = window.session.result
        selection = window.session.selection.selected
        inspector = window.inspector_pages.currentWidget()
        panel = window.history_panel
        assert window.explorer_tabs.tabText(window.explorer_tabs.indexOf(panel)) == 'History'
        window.explorer_tabs.setCurrentWidget(panel)
        panel.tree.setCurrentItem(panel.tree.topLevelItem(0).child(0).child(0))
        panel.filter.setCurrentText('Gameplay')
        panel.live_button.click()
        assert window.session.frame is frame and window.session.result is result
        assert window.session.selection.selected == selection
        assert window.inspector_pages.currentWidget() is inspector
    finally:
        window.close()
        app.processEvents()
