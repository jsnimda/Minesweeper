import numpy as np
import pytest
from PySide6.QtTest import QSignalSpy

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.inspection.explorer import explorer_items
from recognition_lab.recognition.results import Crop, GeometryResult, NumericFailure, RecognitionResult
from recognition_lab.viewer import visualization_scope
from tests.integration.test_visualization_scope import fixture, find_item


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


@pytest.fixture
def window(app):
    window = MainWindow()
    window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'test'))
    window.recognition_controller.accept_result(fixture())
    try:
        yield window
    finally:
        window.close(); app.processEvents()


def geometry_update(window, extra=False):
    state = window.session.selection
    old = state.snapshot.result
    grids = list(old.grids)
    if extra:
        grids.append(GeometryResult(1, Crop((5, 30, 95, 90), False), None))
    state.replace(RecognitionResult(old.detections, grids, detection_provenance=old.detection_provenance),
                  geometry_update=True, fallback_to_first_grid=True)
    window.refresh_snapshot()


@pytest.mark.parametrize('group_index', [0, 2])
def test_logical_group_survives_geometry_update_with_override_and_new_scope(window, group_index):
    state = window.session.selection
    group = explorer_items(state.snapshot)[group_index]
    window.result_tree.setCurrentItem(find_item(window.result_tree, group.identity))
    assert state.selected is None
    requested = group_index == 2
    window.layer_widgets['boundaries'].setChecked(requested)
    assert window.visualization_state.overrides == {'boundaries': requested}
    manual = dict(window.visualization_state.manual)
    previous = state.detection_identity
    geometry_update(window, extra=True)
    identity = window.result_tree_controller.current_identity()
    assert state.detection_identity is previous and identity.kind == group.identity.kind
    assert identity.index == group.identity.index and state.selected is None
    assert window.visualization_state.overrides == {'boundaries': requested}
    assert window.layer_widgets['boundaries'].isChecked() == requested
    assert window.visualization_state.manual == manual
    if group_index == 0:
        assert window.visualization_state.scope.grids == {0, 2}
    else:
        assert window.visualization_state.scope.grids == set()


def test_overview_and_detection_context_continuity(window):
    state = window.session.selection
    window.result_tree.setCurrentItem(None)
    window.layer_widgets['boundaries'].setChecked(False)
    geometry_update(window)
    assert window.result_tree_controller.current_identity() is None
    assert window.visualization_state.overrides == {'boundaries': False}
    assert window.visualization_state.scope.detections is None
    state.replace(fixture(), fallback_to_first_grid=True)
    window.refresh_snapshot()
    assert window.result_tree_controller.current_identity() is None
    assert window.visualization_state.overrides == {'boundaries': False}
    identity = state.snapshot.detection_id(1)
    window.result_tree.setCurrentItem(find_item(window.result_tree, identity))
    assert window.visualization_state.overrides == {}
    window.layer_widgets['boundaries'].setChecked(False)
    geometry_update(window, extra=True)
    assert state.detection_index() == 1
    assert window.visualization_state.overrides == {'boundaries': False}
    assert window.visualization_state.scope.grids == {0, 2}
    window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'next'))
    assert window.visualization_state.overrides == {}
    assert window.visualization_state.scope.detections is None


def test_geometry_and_derived_context_survive_unrelated_updates(window):
    state = window.session.selection
    grid = state.snapshot.geometry_id(0)
    window.result_tree.setCurrentItem(find_item(window.result_tree, grid))
    window.layer_widgets['detections'].setChecked(True)
    detection = state.snapshot.result.detections[0]
    state.numeric_results[0] = NumericFailure(detection, 'first', '')
    window.refresh_derived_results()
    assert window.result_tree_controller.current_identity() == grid
    assert window.visualization_state.overrides == {'detections': True}
    numeric = next(child.identity for group in explorer_items(state.snapshot, state)
                   for item in group.children for child in item.children if child.identity.kind == 'numeric')
    window.result_tree.setCurrentItem(find_item(window.result_tree, numeric))
    window.layer_widgets['boundaries'].setChecked(True)
    other = state.snapshot.result.detections[5]
    state.numeric_results[5] = NumericFailure(other, 'second', '')
    window.refresh_derived_results()
    assert window.result_tree_controller.current_identity() == numeric
    assert window.visualization_state.overrides == {'boundaries': True}
    state.numeric_results.clear()
    window.refresh_derived_results()
    assert window.result_tree_controller.current_identity() is None
    assert window.visualization_state.overrides == {}


def test_association_called_only_for_groups_and_reused(window, monkeypatch):
    calls = []
    original = visualization_scope.associate_games
    monkeypatch.setattr(visualization_scope, 'associate_games', lambda ds: calls.append(ds) or original(ds))
    state = window.session.selection
    for identity in (state.snapshot.detection_id(0), state.snapshot.geometry_id(0)):
        window.result_tree.setCurrentItem(find_item(window.result_tree, identity))
        window.redraw(); window.redraw()
    assert not calls
    group = explorer_items(state.snapshot)[0]
    window.result_tree.setCurrentItem(find_item(window.result_tree, group.identity))
    window.redraw(); window.redraw()
    assert len(calls) == 1
    geometry_update(window, extra=True)
    assert len(calls) == 1 and window.visualization_state.scope.grids == {0, 2}
    other = explorer_items(state.snapshot)[1]
    window.result_tree.setCurrentItem(find_item(window.result_tree, other.identity))
    assert len(calls) == 1


def test_grid_action_and_checkbox_sync_without_overwriting_preferences(window):
    state = window.visualization_state
    manual = dict(state.manual)
    action = window.actions['grid']; checkbox = window.layer_widgets['boundaries']
    spy = QSignalSpy(action.toggled)
    group = explorer_items(window.session.selection.snapshot)[0]
    window.result_tree.setCurrentItem(find_item(window.result_tree, group.identity))
    assert checkbox.isChecked() and action.isChecked()
    assert state.manual == manual and spy.count() == 0
    action.setEnabled(True)
    action.trigger()
    assert not action.isChecked() and not checkbox.isChecked()
    assert state.overrides == {'boundaries': False} and state.manual == manual
    window.redraw(); window.redraw()
    assert not action.isChecked() and not checkbox.isChecked() and spy.count() == 1
    window.visualization_mode.setCurrentText('Manual')
    assert action.isChecked() == checkbox.isChecked() == manual['boundaries']
    assert state.overrides == {} and state.manual == manual
