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
    assert overview == VisualizationScope()
    one, two, loose = (resolve_visualization(snapshot, item.identity) for item in groups)
    assert one.detections == {1, 3, 5} and one.grids == {0}
    assert two.detections == {0, 2, 4} and two.grids == {1}
    assert loose.detections == {6}
    grid = resolve_visualization(snapshot, snapshot.detection_id(1))
    assert grid.detections == {1} and grid.grids == {0}
    assert resolve_visualization(snapshot, snapshot.geometry_id(1)).grids == {1}
    state.numeric_results[0] = NumericFailure(snapshot.result.detections[0], 'bad', '')
    numeric = ResultId(snapshot.detection_id(0).snapshot, 'numeric', 0)
    assert resolve_visualization(snapshot, numeric).detections == {0}
    state._cells[snapshot.geometry_id(1)] = 'fake'
    state._eligible = lambda identity, value: value == 'fake'
    cell = ResultId(snapshot.detection_id(0).snapshot, 'cell', 1)
    cell_view = resolve_visualization(snapshot, cell)
    assert cell_view.grids == {1}
    stale = ResultId(object(), 'game', groups[0].identity.index)
    stale_view = resolve_visualization(snapshot, stale)
    assert stale_view.detections is None


def test_geometry_result_and_fitted_lattice_share_grid_scope():
    compact = SimpleNamespace(final_lattice=object(), candidate_geometry=None,
                              accepted=False, status='incomplete', reasons=())
    result = RecognitionResult(
        [Detection('grid', .9, (0, 0, 10, 10))],
        [GeometryResult(0, Crop((0, 0, 10, 10), False), compact)],
    )
    state = RecognitionSelection(); state.replace(result)
    geometry = state.snapshot.geometry_id(0)
    lattice = ResultId(geometry.snapshot, 'lattice', 0)

    assert resolve_visualization(state.snapshot, geometry).grids == {0}
    assert resolve_visualization(state.snapshot, lattice).grids == {0}


def test_diagnostic_scopes_and_individual_observations():
    result, trials, boundary = example()
    state = RecognitionSelection(); state.replace(result)
    snapshot = state.snapshot; groups = nodes(snapshot)
    preliminary = resolve_visualization(snapshot, groups['preliminary'].id)
    assert preliminary.diagnostic_boxes == (result.grids[0].compact_result.search.domain,)
    trial = resolve_visualization(snapshot, groups['preliminary'].children[0].id)
    assert len(trial.diagnostic_boxes) == 1
    plan = resolve_visualization(snapshot, groups['plan'].id)
    assert len(plan.plan_boxes) == 1
    obs = resolve_visualization(snapshot, groups['observations'].children[1].id)
    assert obs.observation == 1 and obs.grids == {0}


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
         image_size=(300, 100), scope=view)
    assert any('game_region' in label for label in canvas.labels)
    assert 'left' in canvas.labels and 'right' not in canvas.labels and 'outside' not in canvas.labels
    assert (0, 0, 100, 100) in canvas.rectangles and (100, 0, 200, 100) not in canvas.rectangles
    canvas = Canvas()
    draw(canvas, result, {'detections': True, 'numeric': True}, numeric_labels=((0, 'right'), (5, 'left')),
         image_size=(300, 100))
    assert 'left' in canvas.labels and 'right' in canvas.labels
    canvas = Canvas()
    draw(canvas, result, {'detection_labels': True}, RecognitionStyle(), 1, 1, scope=view)
    assert canvas.labels == ['grid 0.90', 'game_region 0.90', 'mine_counter 0.90']
    assert all(style == skia.Paint.kFill_Style for _, _, style in canvas.paints)


def test_observation_renderer_excludes_other_tiles():
    from recognition_lab.inspection.observation_view import canvas_bounds
    result, _, boundary = example(); state = RecognitionSelection(); state.replace(result)
    identity = nodes(state.snapshot)['observations'].children[1].id
    view = resolve_visualization(state.snapshot, identity)
    canvas = Canvas()
    draw(canvas, result, {'tiles': True, 'initial_tiles': True, 'retry_tiles': True}, scope=view)
    assert canvas_bounds(boundary.observations[1].prepared) in canvas.rectangles
    assert canvas_bounds(boundary.observations[0].prepared) not in canvas.rectangles
    assert canvas_bounds(boundary.observations[2].prepared) not in canvas.rectangles


def test_snapshot_lifecycle_preserves_manual_visibility_and_scope(app):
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
        assert not window.layer_widgets['detection_labels'].isChecked()
        assert not window.layer_widgets['boundaries'].isChecked()
        assert window.visualization_state.scope.detections == {1}
        assert window.canvas.transform == transform
        group = explorer_items(state.snapshot)[0]
        tree.setCurrentItem(find_item(tree, group.identity))
        assert not window.layer_widgets['boundaries'].isChecked()
        assert not window.layer_widgets['detection_labels'].isChecked()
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
    scope = resolve_visualization(state.snapshot, state.snapshot.detection_id(0))
    assert scope.detections == {0} and scope.grids == set()
    right = resolve_visualization(state.snapshot, explorer_items(state.snapshot)[1].identity)
    assert right.grids == {1}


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
    assert available['detections'] and available['detection_labels']
    assert not available['numeric']  # globally present result belongs to the other game's scope
    assert available['boundaries'] and available['crops']
    assert available['tiles'] and not available['initial_tiles'] and available['retry_tiles']

    observation = VisualizationScope(detections=frozenset((1,)), grids=frozenset((0,)),
                                     observation=1)
    unavailable = rendering_availability(result, observation, (), source_image=True)
    assert unavailable['detections']
    assert not unavailable['tiles'] and not unavailable['retry_tiles']
    assert not any(rendering_availability(result, game_one, ((0, 'x'),), source_image=False).values())

    empty = VisualizationScope(detections=frozenset(), grids=frozenset())
    empty_availability = rendering_availability(result, empty, ((0, 'global'),), source_image=True)
    assert empty_availability['detections'] and not empty_availability['numeric']
    assert not empty_availability['detection_labels']
    assert not rendering_availability(result, game_one, (), source_image=False)['detection_labels']


def test_cell_and_solver_availability_across_games(app, monkeypatch):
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
        monkeypatch.setattr(main_window, 'visible_solver_results', lambda *args: (solver_result,))
        monkeypatch.setattr(main_window, 'solver_overlay_description', lambda *args, **kwargs: 'solver')
        window.content_mode.setCurrentText('Source image')
        window.result_tree.setCurrentItem(find_item(window.result_tree, groups[0].identity))
        assert window.visualization_state.availability['cell']
        assert window.visualization_state.availability['solver']
        window.result_tree.setCurrentItem(find_item(window.result_tree, groups[1].identity))
        assert window.visualization_state.availability['cell']
        assert window.visualization_state.availability['solver']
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
        assert boundaries.isEnabled() and boundaries.isChecked()
        boundaries.setChecked(False)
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
        assert window.visualization_state.effective('detections') is False
        assert window.layer_widgets['detection_labels'].isEnabled()
        assert window.visualization_state.effective('detection_labels')

        assert window.visualization_state.scope is scope
        assert numeric.isEnabled() and not window.layer_widgets['detections'].isChecked()
    finally:
        window.close(); app.processEvents()


def test_automatic_geometry_diagnostics_follow_selection(app):
    from dataclasses import replace

    from recognition_lab.inspection.observation_view import canvas_bounds

    result, trials, boundary = example()
    grid = result.grids[0]
    lattice = SimpleNamespace(ambiguous=False, origin_x=10, origin_y=20, pitch_x=32, pitch_y=32)
    grid.compact_result = replace(grid.compact_result, lattice_evidence=SimpleNamespace(lattice=lattice, global_phase=None))
    result.grids.append(GeometryResult(0, Crop((80, 20, 150, 100), False), None))
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((200, 200, 3), dtype=np.uint8), None, 'test'))
        window.recognition_controller.accept_result(result)
        for widget in window.layer_widgets.values():
            widget.setChecked(False)
        snapshot = window.session.selection.snapshot
        groups = nodes(snapshot)
        all_tiles = [canvas_bounds(obs.prepared) for obs in boundary.observations]
        plan_boxes = [canvas_bounds(tile) for tile in grid.compact_result.plan.prepared.tiles]
        cases = [
            (snapshot.geometry_id(0), [grid.crop.box], ('crops',)),
            (groups['preliminary'].id, [grid.compact_result.search.domain], ('crops',)),
            *((node.id, [canvas_bounds(trial.prepared)], ('crops',))
              for node, trial in zip(groups['preliminary'].children, trials)),
            (groups['plan'].id, plan_boxes, ('tiles', 'initial_tiles')),
            (groups['observations'].id, all_tiles, ('tiles', 'initial_tiles', 'retry_tiles')),
            *((node.id, [box], ('tiles', 'initial_tiles' if i == 0 else 'retry_tiles'))
              for i, (node, box) in enumerate(zip(groups['observations'].children, all_tiles))),
            (groups['lattice'].id, [], ()),
            (groups['observations'].id, all_tiles, ('tiles', 'initial_tiles', 'retry_tiles')),
            (groups['validation'].id, [], ()),
            (snapshot.geometry_id(0), [grid.crop.box], ('crops',)),
            (snapshot.detection_id(0), [], ()),
            (None, [], ()),
        ]

        class DiagnosticCanvas(Canvas):
            def saveLayerAlpha(self, *args): return 1
            def restoreToCount(self, count): pass

        def rendered():
            canvas = DiagnosticCanvas()
            hits = window.canvas.visualization(canvas, 1, 1)
            rectangles = [box for box, (_, _, style) in zip(canvas.rectangles, canvas.paints)
                          if style == skia.Paint.kStroke_Style]
            return rectangles, canvas.labels, hits

        def preferences():
            settings = window.app_settings
            return {key: settings.value(key) for key in settings.allKeys() if key.startswith('layers/')}

        for identity, expected, layer_keys in cases:
            saved = preferences()
            window.result_tree.setCurrentItem(find_item(window.result_tree, identity) if identity else None)
            automatic = rendered()
            assert automatic[0] == expected, identity
            assert not any(widget.isChecked() for widget in window.layer_widgets.values())
            assert preferences() == saved
            for key in layer_keys:
                window.layer_widgets[key].setChecked(True)
            assert rendered() == automatic
            for key in layer_keys:
                window.layer_widgets[key].setChecked(False)

        # Manual crops still follow the selected grid or diagnostic box.
        window.layer_widgets['crops'].setChecked(True)
        window.result_tree.setCurrentItem(find_item(window.result_tree, groups['plan'].id))
        assert rendered()[0] == [grid.crop.box, *plan_boxes]
        window.result_tree.setCurrentItem(find_item(window.result_tree, snapshot.detection_id(0)))
        assert rendered()[0] == [item.crop.box for item in result.grids]
    finally:
        window.close()
        app.processEvents()


def test_show_overlays_hides_automatic_diagnostics(app):
    from recognition_lab.viewer.viewport import ViewportTransform

    result, _, _ = example()
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((200, 200, 3), dtype=np.uint8), None, 'test'))
        window.recognition_controller.accept_result(result)
        for widget in window.layer_widgets.values():
            widget.setChecked(False)
        window.pixel_grid.setChecked(False)
        window.show()
        app.processEvents()
        geometry = window.session.selection.snapshot.geometry_id(0)
        window.result_tree.setCurrentItem(find_item(window.result_tree, geometry))
        window.actions['geometry_viewer'].trigger()
        app.processEvents()
        window.canvas.set_transform(ViewportTransform(1))
        window.result_tree.setCurrentItem(None)
        baseline = window.canvas.grab().toImage()
        window.result_tree.setCurrentItem(find_item(window.result_tree, geometry))
        window.actions['geometry_viewer'].trigger()
        app.processEvents()
        visible = window.canvas.grab().toImage()
        assert visible != baseline
        window.show_overlays.setChecked(False)
        assert window.canvas.grab().toImage() == baseline
        window.show_overlays.setChecked(True)
        assert window.canvas.grab().toImage() == visible
        assert not window.layer_widgets['crops'].isChecked()
    finally:
        window.close()
        app.processEvents()
