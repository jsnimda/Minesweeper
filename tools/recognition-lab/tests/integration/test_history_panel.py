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
        assert iteration.isExpanded() and iteration.childCount() == 8
        assert 'Intermediate capture' in iteration.child(1).toolTip(0)
        assert 'Final capture' in iteration.child(4).toolTip(0)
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


def test_composition_uses_only_prior_patches_and_exact_pixels():
    from recognition_lab.inspection.history_preview import CAPTURES, base_image, compose, patch, render

    first, second = CAPTURES['O-006'], CAPTURES['O-009']
    early, late = compose(first), compose(second)
    x, y, w, h = first.rect
    assert np.array_equal(early[y:y+h, x:x+w], patch(first))
    x, y, w, h = second.rect
    assert np.array_equal(late[y:y+h, x:x+w], patch(second))
    assert np.array_equal(early[65, 80], base_image()[65, 80])
    assert np.array_equal(render(second, 'Raw capture'), patch(second))
    focused = render(second, 'Capture focus', opacity=50, boundaries=False)
    assert np.array_equal(focused[y:y+h, x:x+w], late[y:y+h, x:x+w])
    assert np.array_equal(focused[0, 0], late[0, 0] // 2)
    provenance = render(second, 'Capture provenance', boundaries=False)
    assert np.array_equal(provenance[13, 13], (late[13, 13].astype(np.uint16) + first.color) // 2)
    assert np.array_equal(provenance[30, 40], (late[30, 40].astype(np.uint16) + second.color) // 2)
    assert not np.array_equal(render(second, 'Composite image', boundaries=True),
                              render(second, 'Composite image', boundaries=False))


def test_capture_viewer_modes_isolation_and_restore(app, isolate_window_project_root):
    from recognition_lab.viewer.viewport import ViewportTransform
    from recognition_lab.inspection.history_preview import CAPTURES, patch

    window = MainWindow()
    try:
        window.set_frame(Frame(np.full((80, 112, 3), 7, dtype=np.uint8), None, 'live'))
        window.canvas.set_transform(ViewportTransform(2, 13, 17))
        transform = window.canvas.transform
        frame, result = window.session.frame, window.session.result
        selection = window.session.selection.selected
        panel, view = window.history_panel, window.history_viewer
        capture = panel.tree.topLevelItem(0).child(2).child(0).child(1)
        panel.tree.setCurrentItem(capture)
        assert view.active and view.capture.id == 'O-006'
        assert view.mode.currentText() == 'Capture focus'
        assert 'HISTORICAL PREVIEW' in window.content_label.text()
        assert not window.actions['all'].isEnabled() and not window.actions['open_image'].isEnabled()
        assert not window.actions['play_next_step'].isEnabled() and not window.result_tree.isEnabled()
        assert window.actions['fit'].isEnabled() and window.history_boundaries.isEnabled()
        view.mode.setCurrentText('Raw capture')
        assert np.array_equal(np.asarray(window.canvas.source_image)[:, :, :3], patch(CAPTURES['O-006']))
        view.mode.setCurrentText('Capture provenance')
        assert 'O-006' in window.legend_label.text()
        view.cursor(window.canvas.inspect_at(1, 1))
        assert 'Preview pixels' in window.cursor_status.text()
        assert 'Desktop' not in window.cursor_status.text()
        window.viewer_clicked(None)
        assert window.session.frame is frame and window.session.result is result
        assert window.session.selection.selected == selection
        panel.filter.setCurrentText('Recognition')
        assert not view.active and window.canvas.transform == transform
        assert np.array_equal(np.asarray(window.canvas.source_image)[:, :, :3], frame.image)
        assert not window.history_boundaries.isEnabled() and window.result_tree.isEnabled()
        assert window.actions['open_image'].isEnabled()
    finally:
        window.close()
        app.processEvents()
