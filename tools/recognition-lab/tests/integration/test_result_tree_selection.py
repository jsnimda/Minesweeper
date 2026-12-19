import numpy as np
import pytest
from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTreeWidgetItem
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_result_tree_updates_the_authoritative_selection():
    from recognition_lab.app.main_window import MainWindow

    compact = SimpleNamespace(
        status="rejected",
        accepted=False,
        candidate_geometry=None,
        final_lattice=None,
        reasons=("boundary_disagreement",),
    )
    grid = GeometryResult(
        detection_index=0,
        crop=Crop((0, 0, 30, 30), False),
        compact_result=compact,
    )
    result = RecognitionResult([Detection("grid", 1.0, (0, 0, 30, 30))], [grid])
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    state = window.session.selection
    state.replace(result)
    geometry = state.snapshot.roots[0].children[0]
    validation = geometry.children[0]
    assert validation.id.kind == "validation"
    calls = []
    window.show_diagnostics = lambda: calls.append("diagnostics")
    window.redraw = lambda: calls.append("redraw")
    window.update_empty_states = lambda: calls.append("empty")
    window.update_action_states = lambda: calls.append("actions")
    item = QTreeWidgetItem()
    item.setData(0, Qt.ItemDataRole.UserRole, validation.id)
    window.result_tree.currentItemChanged.emit(item, None)
    assert state.selected == validation.id
    assert state.resolve() is grid.compact_result
    assert state.grid() is grid
    assert calls == ["diagnostics", "redraw", "empty", "actions"]

    window.result_tree.currentItemChanged.emit(None, item)
    assert state.selected is None and state.grid() is None
    assert calls == ["diagnostics", "redraw", "empty", "actions"] * 2

    state.replace(result)
    window.result_tree.currentItemChanged.emit(item, None)
    assert state.selected is None
    assert calls == ["diagnostics", "redraw", "empty", "actions"] * 3
    window.close()
    app.processEvents()


def test_rebuild_expands_selected_ancestors_and_sync_does_not_reenter(monkeypatch):
    from PySide6.QtWidgets import QTreeWidget
    from recognition_lab.inspection.result_tree_controller import ResultTreeController
    from recognition_lab.recognition.state import RecognitionSelection
    from tests.support.observations import example, nodes

    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget()
    tree.setColumnCount(2)
    state = RecognitionSelection()
    result, _, _ = example()
    state.replace(result)
    leaf = nodes(state.snapshot)['observations'].children[1].id
    state.select(leaf)
    changed, navigated, scrolled = [], [], []
    monkeypatch.setattr(tree, 'scrollToItem', scrolled.append)
    controller = ResultTreeController(tree, state, lambda: changed.append(state.selected), navigated.append)
    controller.rebuild()
    geometry = tree.topLevelItem(0).child(0).child(0)
    trials, observations = geometry.child(0), geometry.child(2)
    item = observations.child(1)
    assert not changed and tree.currentItem() is item and scrolled == [item]
    assert item.data(0, Qt.ItemDataRole.UserRole) == leaf
    assert item.text(0) == item.toolTip(0) == 'Observation 1'
    assert item.text(1) == item.toolTip(1) == 'Retry · Evidence available'
    assert geometry.isExpanded() and observations.isExpanded() and not trials.isExpanded()
    tree.itemDoubleClicked.emit(item, 1)
    assert navigated == [leaf]
    trial = nodes(state.snapshot)['preliminary'].children[0].id
    state.select(trial)
    controller.sync_selection()
    assert tree.currentItem() is trials.child(0) and trials.isExpanded()
    assert not changed and scrolled[-1] is tree.currentItem()
    tree.setCurrentItem(item)
    assert changed == [leaf] and state.selected == leaf
    state.replace(result)
    assert not state.select(leaf)
    controller.sync_selection()
    assert tree.currentItem() is None and not tree.selectedItems() and changed == [leaf]
    controller.rebuild()
    assert not tree.signalsBlocked() and tree.currentItem() is None
    tree.close()
    app.processEvents()


def test_window_synchronizes_hits_navigation_and_replacement(monkeypatch):
    from PIL import Image
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.capture.frame import Frame

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        frame = Frame(np.array(Image.new('RGB', (80, 80))), None, 'test')
        window.set_frame(frame)
        result = RecognitionResult([Detection('grid', .99, (0, 0, 30, 30)), Detection('timer', .86, (2, 3, 9, 8))])
        window.recognition_controller.accept_result(result)
        state = window.session.selection
        timer = window.result_tree.topLevelItem(0).child(1)
        identity = state.snapshot.detection_id(1)
        assert window.result_tree.currentItem() is window.result_tree.topLevelItem(0).child(0)
        point = window.canvas.transform.to_viewport(4, 5)
        window.viewer_clicked(point)
        assert state.selected == identity and window.result_tree.currentItem() is timer
        window.vector_opacity.setValue(0)
        window.viewer_clicked(point)
        assert state.selected == identity and window.result_tree.currentItem() is timer
        window.vector_opacity.setValue(100)
        window.layer_widgets['detections'].setChecked(False)
        window.viewer_clicked(point)
        assert state.selected == identity
        window.content_mode.setCurrentText('Known mask')
        regions = []
        monkeypatch.setattr(window.canvas, 'fit_region', regions.append)
        window.result_tree.itemDoubleClicked.emit(timer, 0)
        assert regions == [(2, 3, 9, 8)] and window.content_mode.currentText() == 'Source image'
        window.content_mode.setCurrentText('Observation input')
        window.set_frame(frame)
        window.navigate_result(identity)
        assert regions == [(2, 3, 9, 8)] and window.content_mode.currentText() == 'Source image'
        assert not window.result_tree.topLevelItemCount() and window.viewer_content.kind == 'source'
        assert window.canvas.mode == 'fit' and window.cursor_status.text() == 'Cursor: —'
    finally:
        window.close()
        app.processEvents()
