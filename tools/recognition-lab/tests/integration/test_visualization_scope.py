from types import SimpleNamespace

import numpy as np
import pytest
import skia
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTreeWidgetItemIterator

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.inspection.explorer import explorer_items
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, NumericFailure, RecognitionResult
from recognition_lab.recognition.state import RecognitionSelection, ResultId
from recognition_lab.viewer.rendering import RecognitionStyle, draw, rendering_availability
from recognition_lab.viewer.visualization_scope import VisualizationScope, resolve_visualization
from tests.support.observations import example, nodes


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def fixture():
    ds = [Detection('timer', .9, (180, 5, 195, 15)), Detection('grid', .9, (5, 30, 95, 90)),
          Detection('game_region', .9, (100, 0, 200, 100)), Detection('game_region', .9, (0, 0, 100, 100)),
          Detection('grid', .9, (105, 30, 195, 90)), Detection('mine_counter', .9, (5, 5, 20, 15)),
          Detection('timer', .9, (250, 5, 260, 15))]
    grids = [GeometryResult(1, Crop((5, 30, 95, 90), False), None),
             GeometryResult(4, Crop((105, 30, 195, 90), False), None)]
    return RecognitionResult(ds, grids)


def find_item(tree, identity):
    iterator = QTreeWidgetItemIterator(tree)
    while iterator.value() is not None:
        item = iterator.value()
        if item.data(0, Qt.ItemDataRole.UserRole) == identity:
            return item
        iterator += 1
    raise AssertionError(identity)


def test_selection_mapping_and_scopes():
    state = RecognitionSelection(); state.replace(fixture())
    snapshot = state.snapshot
    groups = explorer_items(snapshot)
    assert [item.label for item in groups] == ['Game 1', 'Game 2', 'Unassociated detections']
    overview = resolve_visualization(snapshot, None)
    assert overview.visible == {'detections', 'detection_labels', 'numeric', 'inspection', 'boundaries'}
    one, two, loose = (resolve_visualization(snapshot, item.identity) for item in groups)
    assert one.visible == two.visible == overview.visible
    assert one.scope.detections == {1, 3, 5} and one.scope.grids == {0}
    assert two.scope.detections == {0, 2, 4} and two.scope.grids == {1}
    assert loose.scope.detections == {6} and loose.visible == {'detections', 'detection_labels', 'inspection'}
    assert resolve_visualization(snapshot, snapshot.detection_id(0)).visible == {'detections', 'detection_labels', 'numeric', 'inspection'}
    grid = resolve_visualization(snapshot, snapshot.detection_id(1))
    assert grid.visible == {'detections', 'detection_labels', 'inspection', 'boundaries'}
    assert grid.scope.detections == {1} and grid.scope.grids == {0}
    assert resolve_visualization(snapshot, snapshot.geometry_id(0)).visible == {'boundaries', 'inspection'}
    assert resolve_visualization(snapshot, snapshot.geometry_id(1)).scope.grids == {1}
    state.numeric_results[0] = NumericFailure(snapshot.result.detections[0], 'bad', '')
    numeric = ResultId(snapshot.detection_id(0).snapshot, 'numeric', 0)
    assert resolve_visualization(snapshot, numeric).scope.detections == {0}
    assert resolve_visualization(snapshot, numeric).visible == {'detections', 'detection_labels', 'numeric', 'inspection'}
    state._cells[snapshot.geometry_id(1)] = 'fake'
    state._eligible = lambda identity, value: value == 'fake'
    cell = ResultId(snapshot.detection_id(0).snapshot, 'cell', 1)
    cell_view = resolve_visualization(snapshot, cell)
    assert cell_view.scope.grids == {1} and cell_view.visible == {'cell', 'boundaries', 'inspection'}
    stale = ResultId(object(), 'game', groups[0].identity.index)
    stale_view = resolve_visualization(snapshot, stale)
    assert stale_view.scope.detections is None
    assert stale_view.visible == overview.visible


def test_geometry_result_and_fitted_lattice_keep_grid_boundaries_enabled():
    compact = SimpleNamespace(final_lattice=object(), candidate_geometry=None,
                              accepted=False, status='incomplete', reasons=())
    result = RecognitionResult(
        [Detection('grid', .9, (0, 0, 10, 10))],
        [GeometryResult(0, Crop((0, 0, 10, 10), False), compact)],
    )
    state = RecognitionSelection(); state.replace(result)
    geometry = state.snapshot.geometry_id(0)
    lattice = ResultId(geometry.snapshot, 'lattice', 0)

    assert resolve_visualization(state.snapshot, geometry).visible == {
        'boundaries', 'inspection'
    }
    assert resolve_visualization(state.snapshot, lattice).visible == {
        'boundaries', 'inspection'
    }


def test_diagnostic_scopes_and_individual_observations():
    result, trials, boundary = example()
    state = RecognitionSelection(); state.replace(result)
    snapshot = state.snapshot; groups = nodes(snapshot)
    preliminary = resolve_visualization(snapshot, groups['preliminary'].id)
    assert preliminary.visible == {'detections', 'detection_labels', 'crops', 'inspection'} and preliminary.scope.diagnostic_boxes == (result.grids[0].compact_result.search.domain,)
    trial = resolve_visualization(snapshot, groups['preliminary'].children[0].id)
    assert trial.visible == {'crops', 'inspection'} and len(trial.scope.diagnostic_boxes) == 1
    plan = resolve_visualization(snapshot, groups['plan'].id)
    assert plan.visible == {'detections', 'detection_labels', 'tiles', 'initial_tiles', 'inspection'} and len(plan.scope.plan_boxes) == 1
    obs = resolve_visualization(snapshot, groups['observations'].children[1].id)
    assert obs.scope.observation == 1 and obs.scope.grids == {0}
    validation = resolve_visualization(snapshot, groups['validation'].id)
    assert validation.visible == {'boundaries', 'inspection'}


class Canvas:
    def __init__(self): self.rectangles, self.labels, self.paints = [], [], []
    def drawRect(self, rect, paint):
        self.rectangles.append((rect.left(), rect.top(), rect.right(), rect.bottom()))
        self.paints.append((paint.getColor(), paint.getStrokeWidth(), paint.getStyle()))
    def drawString(self, text, *args): self.labels.append(text)
    def drawLine(self, *args): pass


def test_render_filters_original_detection_and_numeric_indices():
    result = fixture(); state = RecognitionSelection(); state.replace(result)
    group = explorer_items(state.snapshot)[0]
    view = resolve_visualization(state.snapshot, group.identity)
    canvas = Canvas()
    draw(canvas, result, {'detections': True, 'numeric': True}, numeric_labels=((0, 'right'), (5, 'left'), (6, 'outside')),
         image_size=(300, 100), scope=view.scope)
    assert any('game_region' in label for label in canvas.labels)
    assert 'left' in canvas.labels and 'right' not in canvas.labels and 'outside' not in canvas.labels
    assert (0, 0, 100, 100) in canvas.rectangles and (100, 0, 200, 100) not in canvas.rectangles
    canvas = Canvas()
    draw(canvas, result, {'detections': True, 'numeric': True}, numeric_labels=((0, 'right'), (5, 'left')),
         image_size=(300, 100))
    assert 'left' in canvas.labels and 'right' in canvas.labels
    canvas = Canvas()
    draw(canvas, result, {'detection_labels': True}, RecognitionStyle(), 1, 1, scope=view.scope)
    assert canvas.labels == ['grid 0.90', 'game_region 0.90', 'mine_counter 0.90']
    assert all(style == skia.Paint.kFill_Style for _, _, style in canvas.paints)


def test_inspection_outlines_scope_visibility_opacity_and_fixed_style():
    result = fixture()
    state = RecognitionSelection(); state.replace(result)
    scope = resolve_visualization(state.snapshot, explorer_items(state.snapshot)[0].identity).scope
    canvas = Canvas()
    draw(canvas, result, {'inspection': True, 'detections': True},
         RecognitionStyle('screen', 7, .0), 4, 2, scope=scope)
    outline_paints = [(color, width, style) for color, width, style in canvas.paints if style == skia.Paint.kStroke_Style and width == .25]
    assert len(outline_paints) == len(result.detections)  # zero opacity makes every full box effectively hidden
    assert all(color >> 24 == 255 for color, _, _ in outline_paints)
    assert (0, 0, 100, 100) in canvas.rectangles  # outside selected game's scope
    assert all(width == .25 and style == skia.Paint.kStroke_Style for _, width, style in outline_paints)
    for magnification, dpr, width, vector_width, opacity in ((1, 1, 1, .5, .2), (2, 2, .5, 8, 1), (4, 3, .25, 2, .7)):
        scaled = Canvas()
        draw(scaled, result, {'inspection': True, 'detections': True}, RecognitionStyle('image', vector_width, opacity),
             magnification, dpr, scope=scope)
        outline_paints = [(color, width_value) for color, width_value, style in scaled.paints
                          if style == skia.Paint.kStroke_Style and width_value == 1 / magnification]
        outline_widths = [width_value for _, width_value in outline_paints]
        assert len(outline_widths) == len(result.detections) - len(scope.detections)
        assert all(color >> 24 == 255 for color, _ in outline_paints)
        assert all(value == width for value in outline_widths)
    canvas = Canvas()
    draw(canvas, result, {'inspection': True, 'detections': False},
         RecognitionStyle('image', 6, 1), 4, 2, scope=scope)
    outline_paints = [(color, width) for color, width, style in canvas.paints if style == skia.Paint.kStroke_Style and width == .25]
    assert len(outline_paints) == len(result.detections)
    assert all(color >> 24 == 255 for color, _ in outline_paints)
    assert all(width == .25 for _, width in outline_paints)


def test_observation_renderer_excludes_other_tiles():
    from recognition_lab.inspection.observation_view import canvas_bounds
    result, _, boundary = example(); state = RecognitionSelection(); state.replace(result)
    identity = nodes(state.snapshot)['observations'].children[1].id
    view = resolve_visualization(state.snapshot, identity)
    canvas = Canvas()
    draw(canvas, result, {key: True for key in view.visible}, scope=view.scope)
    assert canvas_bounds(boundary.observations[1].prepared) in canvas.rectangles
    assert canvas_bounds(boundary.observations[0].prepared) not in canvas.rectangles
    assert canvas_bounds(boundary.observations[2].prepared) not in canvas.rectangles


def test_mode_preferences_context_and_refresh(app):
    window = MainWindow()
    try:
        assert window.visualization_mode.currentText() == 'Follow selection'
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'test'))
        window.recognition_controller.accept_result(fixture())
        tree = window.result_tree; snapshot = window.session.selection.snapshot
        groups = explorer_items(snapshot)
        first, second = (find_item(tree, groups[i].identity) for i in range(2))
        tree.setCurrentItem(first)
        assert window.visualization_state.scope.detections == {1, 3, 5}
        assert window.layers()['detections'] and window.layers()['numeric'] and window.layers()['boundaries']
        assert window.layers()['inspection']
        window.actions['grid'].trigger()
        assert window.visualization_state.overrides == {'boundaries': False}
        assert not window.visualization_state.effective('boundaries')
        window.stroke_width.setValue(2)
        first.setExpanded(False); first.setExpanded(True)
        window.redraw(); window.result_tree_controller.rebuild(); window.redraw()
        assert not window.layers()['boundaries'] and window.visualization_state.scope.detections == {1, 3, 5}
        second = find_item(tree, groups[1].identity); tree.setCurrentItem(second)
        assert window.layers()['boundaries'] and window.visualization_state.scope.detections == {0, 2, 4}
        assert window.actions['grid'].isChecked()
        window.visualization_mode.setCurrentText('Manual')
        assert not window.layers()['inspection']
        assert window.layers()['detection_labels']
        window.layer_widgets['detection_labels'].setChecked(False)
        assert window.layers()['detections']
        window.layer_widgets['inspection'].setChecked(True)
        assert window.visualization_state.scope.detections is None
        window.layer_widgets['boundaries'].click()
        first = find_item(tree, groups[0].identity); tree.setCurrentItem(first)
        assert not window.layers()['boundaries'] and window.visualization_state.scope.detections is None
        window.visualization_mode.setCurrentText('Follow selection')
        assert window.visualization_state.scope.detections == {1, 3, 5}
        window.layer_widgets['boundaries'].setChecked(False)
        window.layer_widgets['inspection'].setChecked(False)
        window.visualization_mode.setCurrentText('Manual')
        assert not window.layers()['boundaries']
        assert window.stroke_width.value() == 2
        window.app_settings.sync()
    finally:
        window.close(); app.processEvents()
    restored = MainWindow()
    try:
        assert restored.visualization_mode.currentText() == 'Manual'
        assert not restored.layer_widgets['boundaries'].isChecked()
        assert restored.layer_widgets['inspection'].isChecked()
        assert restored.layer_widgets['detections'].isChecked()
        assert not restored.layer_widgets['detection_labels'].isChecked()
    finally:
        restored.close(); app.processEvents()


def test_follow_inspection_preference_is_independent_and_persistent(app):
    window = MainWindow()
    try:
        assert window.layer_widgets['inspection'].isChecked()
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'first'))
        window.recognition_controller.accept_result(fixture())
        tree = window.result_tree
        groups = explorer_items(window.session.selection.snapshot)
        tree.setCurrentItem(find_item(tree, groups[0].identity))
        window.layer_widgets['inspection'].setChecked(False)
        tree.setCurrentItem(find_item(tree, groups[1].identity))
        assert not window.layer_widgets['inspection'].isChecked()
        tree.setCurrentItem(None)
        assert not window.layer_widgets['inspection'].isChecked()
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'second'))
        assert not window.layer_widgets['inspection'].isChecked()
        window.visualization_mode.setCurrentText('Manual')
        assert not window.layer_widgets['inspection'].isChecked()
        window.layer_widgets['inspection'].setChecked(True)
        window.visualization_mode.setCurrentText('Follow selection')
        assert not window.layer_widgets['inspection'].isChecked()
        window.app_settings.sync()
    finally:
        window.close(); app.processEvents()

    restored = MainWindow()
    try:
        assert restored.layer_widgets['inspection'].isChecked() is False
        assert restored.visualization_state.manual['inspection'] is True
        assert restored.visualization_state.follow_inspection is False
    finally:
        restored.close(); app.processEvents()


def test_snapshot_lifecycle_and_scoped_temporary_adjustments(app):
    window = MainWindow()
    try:
        frame = Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'test')
        window.set_frame(frame)
        result = fixture()
        window.recognition_controller.accept_result(result)
        state = window.session.selection; tree = window.result_tree
        identity = state.snapshot.detection_id(1)
        tree.setCurrentItem(find_item(tree, identity))
        window.layer_widgets['boundaries'].setChecked(False)
        window.layer_widgets['detection_labels'].setChecked(False)
        assert window.layer_widgets['detections'].isChecked()
        transform = window.canvas.transform
        replacement = RecognitionResult(result.detections, result.grids,
                                        detection_provenance=result.detection_provenance)
        state.replace(replacement, geometry_update=True)
        window.refresh_snapshot()
        assert state.detection() is result.detections[1]
        assert not window.layer_widgets['detection_labels'].isChecked()
        assert not window.layer_widgets['boundaries'].isChecked()
        window.clear_run_all_result_selection()
        window.redraw()
        assert window.layer_widgets['detection_labels'].isChecked()
        window.layer_widgets['detection_labels'].setChecked(False)
        window.layer_widgets['boundaries'].setChecked(False)
        assert not window.layer_widgets['boundaries'].isChecked()
        assert window.visualization_state.scope.detections == {1}
        assert window.canvas.transform == transform
        group = explorer_items(state.snapshot)[0]
        tree.setCurrentItem(find_item(tree, group.identity))
        assert window.layer_widgets['boundaries'].isChecked()
        assert window.layer_widgets['detection_labels'].isChecked()
        old_identity = group.identity
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'new'))
        assert window.result_tree_controller.current_identity() is None
        assert window.visualization_state.scope.detections is None
        assert window.layers()['detections'] and window.layers()['numeric']
        window.recognition_controller.accept_result(fixture())
        assert old_identity.snapshot is not window.session.selection.snapshot.detection_id(0).snapshot
    finally:
        window.close(); app.processEvents()


def test_derived_invalidation_returns_to_overview_and_preserves_desktop(app):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'test'))
        window.recognition_controller.accept_result(fixture())
        state = window.session.selection; snapshot = state.snapshot
        index = 0
        state.numeric_results[index] = NumericFailure(snapshot.result.detections[index], 'error', '')
        window.refresh_derived_results()
        identity = ResultId(snapshot.detection_id(index).snapshot, 'numeric', index)
        window.result_tree.setCurrentItem(find_item(window.result_tree, identity))
        assert window.visualization_state.scope.detections == {index}
        window.overlay_layer_widgets['numeric'].setChecked(False)
        window.opacity.setValue(.4)
        state.clear_numeric()
        window.refresh_derived_results()
        assert window.result_tree_controller.current_identity() is None
        assert window.visualization_state.scope.detections is None
        assert not window.overlay_layer_widgets['numeric'].isChecked() and window.opacity.value() == .4
    finally:
        window.close(); app.processEvents()


def test_scopes_exclude_invalid_geometry_ownership():
    result = fixture()
    result.grids.append(GeometryResult(0, Crop((0, 0, 1, 1), False), None))
    state = RecognitionSelection(); state.replace(result)
    scope = resolve_visualization(state.snapshot, state.snapshot.detection_id(0)).scope
    assert scope.detections == {0} and scope.grids == set()
    right = resolve_visualization(state.snapshot, explorer_items(state.snapshot)[1].identity)
    assert right.scope.grids == {1}


def test_render_availability_matches_scope_and_actual_observation_prerequisites():
    result = fixture()
    # One stored observation, deliberately at a non-initial index: eligibility is index based.
    search = SimpleNamespace(observations=(object(),), initial_indices=(1,))
    result.grids[0].compact_result = SimpleNamespace(
        boundary_search=search,
        candidate_geometry=SimpleNamespace(x_edges=np.array([0, 1]), y_edges=np.array([0, 1])),
        accepted=True,
    )
    game_one = VisualizationScope(detections=frozenset((1, 3, 5)), grids=frozenset((0,)))
    available = rendering_availability(result, game_one, ((0, 'only other game'),), source_image=True)
    assert available['detections'] and available['detection_labels'] and available['inspection']
    assert not available['numeric']  # globally present result belongs to the other game's scope
    assert available['boundaries'] and available['crops']
    assert available['tiles'] and not available['initial_tiles'] and available['retry_tiles']

    observation = VisualizationScope(detections=frozenset((1,)), grids=frozenset((0,)),
                                     observation=1)
    unavailable = rendering_availability(result, observation, (), source_image=True)
    assert unavailable['detections'] and unavailable['inspection']
    assert not unavailable['tiles'] and not unavailable['retry_tiles']
    assert not any(rendering_availability(result, game_one, ((0, 'x'),), source_image=False).values())

    empty = VisualizationScope(detections=frozenset(), grids=frozenset())
    empty_availability = rendering_availability(result, empty, ((0, 'global'),), source_image=True)
    assert not empty_availability['detections'] and not empty_availability['numeric']
    assert not empty_availability['detection_labels']
    assert not rendering_availability(result, game_one, (), source_image=False)['detection_labels']
    assert empty_availability['inspection']
    canvas = Canvas()
    draw(canvas, result, {'detections': empty_availability['detections'],
                          'inspection': empty_availability['inspection']},
         RecognitionStyle('image'), 2, 1, scope=empty)
    assert len(canvas.rectangles) == len(result.detections) and not canvas.labels


def test_scoped_cell_and_solver_availability_across_games(app, monkeypatch):
    import recognition_lab.app.main_window as main_window

    window = MainWindow()
    try:
        window.show_diagnostics = lambda: None
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'scoped overlays'))
        result = fixture()
        window.recognition_controller.accept_result(result)
        state = window.session.selection
        groups = explorer_items(state.snapshot)
        cell_values = ((SimpleNamespace(index=0), object()),)
        state.cell_results = lambda: cell_values
        solver_result = SimpleNamespace(request=SimpleNamespace(
            recognition=SimpleNamespace(grid=result.grids[0])), analysis=object())
        monkeypatch.setattr(main_window, 'visible_solver_result', lambda *args: solver_result)
        monkeypatch.setattr(main_window, 'solver_overlay_description', lambda *args, **kwargs: 'solver')
        window.content_mode.setCurrentText('Source image')
        window.result_tree.setCurrentItem(find_item(window.result_tree, groups[0].identity))
        assert window.visualization_state.availability['cell']
        assert window.visualization_state.availability['solver']
        window.result_tree.setCurrentItem(find_item(window.result_tree, groups[1].identity))
        assert not window.visualization_state.availability['cell']
        assert not window.visualization_state.availability['solver']
    finally:
        window.close(); app.processEvents()


def test_pixel_grid_availability_tracks_zoom_without_clearing_request(app):
    from recognition_lab.viewer.viewport import ViewportTransform

    window = MainWindow()
    try:
        assert window.pixel_grid.isEnabled() and window.toolbar_pixel_grid.isEnabled()
        window.toolbar_pixel_grid.trigger()
        assert window.pixel_grid.isChecked()
        window.set_frame(Frame(np.zeros((100, 100, 3), dtype=np.uint8), None, 'pixel grid'))
        window.show()
        app.processEvents()
        window.canvas.set_transform(ViewportTransform(1))
        low_zoom = window.canvas.grab().toImage()
        window.pixel_grid.click()
        assert not window.toolbar_pixel_grid.isChecked()
        assert low_zoom == window.canvas.grab().toImage()
        window.pixel_grid.click()
        assert window.toolbar_pixel_grid.isChecked() and window.canvas.pixel_grid_visible
        scope = window.visualization_state.scope
        visualization = window.canvas.visualization
        window.canvas.set_transform(ViewportTransform(8))
        assert window.pixel_grid.isEnabled() and window.pixel_grid.isChecked()
        assert window.visualization_state.scope is scope and window.canvas.visualization is visualization
        with_grid = window.canvas.grab().toImage()
        window.toolbar_pixel_grid.trigger()
        assert not window.pixel_grid.isChecked()
        assert with_grid != window.canvas.grab().toImage()
        window.toolbar_pixel_grid.trigger()
        assert with_grid == window.canvas.grab().toImage()
        window.canvas.set_transform(ViewportTransform(1))
        assert window.pixel_grid.isEnabled() and window.pixel_grid.isChecked()
        assert window.canvas.pixel_grid_visible
        assert low_zoom == window.canvas.grab().toImage()
    finally:
        window.close(); app.processEvents()


def test_layer_availability_preserves_requests_and_restores_for_manual_scope(app):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((100, 300, 3), dtype=np.uint8), None, 'availability'))
        result = fixture()
        window.recognition_controller.accept_result(result)
        state = window.session.selection
        groups = explorer_items(state.snapshot)
        # A numeric result exists globally but is outside the selected game's scope.
        state.current_numeric_result = lambda index, image, pipeline: (
            SimpleNamespace(inference=SimpleNamespace(text='other game')) if index == 0 else None)
        window.show_diagnostics = lambda: None
        window.redraw()
        first = find_item(window.result_tree, groups[0].identity)
        window.result_tree.setCurrentItem(first)
        numeric = window.layer_widgets['numeric']
        assert numeric.isChecked() and numeric.isEnabled()
        assert 'current scope' in numeric.toolTip()
        assert not window.visualization_state.effective('numeric')
        scope = window.visualization_state.scope
        boundaries = window.layer_widgets['boundaries']
        assert boundaries.isEnabled() and window.actions['grid'].isEnabled()
        assert boundaries.toolTip() in window.actions['grid'].toolTip()
        assert boundaries.isChecked() and window.actions['grid'].isChecked()
        window.actions['grid'].trigger()
        assert not boundaries.isChecked() and not window.actions['grid'].isChecked()
        assert not window.visualization_state.effective('boundaries')
        assert window.visualization_state.scope is scope
        assert window.session.result is result and not window.operations.active

        # Adding an in-scope result restores availability without changing the request.
        state.current_numeric_result = lambda index, image, pipeline: (
            SimpleNamespace(inference=SimpleNamespace(text='in scope')) if index in (0, 5) else None)
        window.redraw()
        assert numeric.isChecked() and window.visualization_state.effective('numeric')
        assert not numeric.toolTip()
        window.layer_widgets['detections'].setChecked(False)
        assert window.layer_widgets['inspection'].isEnabled()
        assert window.visualization_state.effective('detections') is False
        assert window.visualization_state.effective('inspection')
        assert window.visualization_state.overrides['detections'] is False
        assert window.layer_widgets['detection_labels'].isEnabled()
        assert window.visualization_state.effective('detection_labels')

        # Manual is global and retains the user's state across the mode switch.
        window.visualization_mode.setCurrentText('Manual')
        assert window.visualization_state.scope.detections is None
        assert numeric.isEnabled() and window.layer_widgets['detections'].isChecked()
        window.layer_widgets['detections'].setChecked(False)
        assert window.visualization_state.manual['detections'] is False
        assert window.app_settings.value('layers/manual/detections', True, type=bool) is False
        window.app_settings.sync()
    finally:
        window.close(); app.processEvents()
