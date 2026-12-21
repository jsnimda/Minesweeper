import numpy as np
"""Offscreen interaction with real tree, inspector, canvas, and worker delivery."""
from types import SimpleNamespace

import pytest
import skia
from PIL import Image
from PySide6.QtCore import QPoint, QThread, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QTreeWidgetItemIterator

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.models.preparation import preparation_key, preparation_request_key
from recognition_lab.recognition.state import ResultId
from recognition_lab.recognition.results import CompleteRecognition, Detection, RecognitionResult
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.viewer.viewport import ViewportTransform
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.operations import deliver


@pytest.fixture
def window(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.model_controls.device.setCurrentText('cpu')
        window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'test'))
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
        window.pipeline.phase, window.pipeline.phase_id = object(), 2
        window.pipeline.cell, window.pipeline.cell_id = object(), 3
        yield window
    finally:
        if window.operations.active:
            deliver(app, window.operations)
        window.close()
        app.processEvents()


def inspect(window, x, y):
    point = window.canvas.transform.to_viewport(x, y)
    window.viewer_content.update_cursor_status(window.canvas.inspect_at(*point))
    return window.cursor_status.text()


def click(window, x, y):
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(x, y))


def render(window):
    surface = skia.Surface(32, 20)
    canvas = surface.getCanvas()
    canvas.clear(0xffffffff)
    window.canvas.visualization(canvas, 1, 1)
    return surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)


def find_result_item(tree, identity):
    iterator = QTreeWidgetItemIterator(tree)
    while iterator.value() is not None:
        item = iterator.value()
        if item.data(0, Qt.ItemDataRole.UserRole) == identity:
            return item
        iterator += 1
    raise AssertionError(identity)


def result_tree_expansion(tree):
    iterator = QTreeWidgetItemIterator(tree)
    expanded = {}
    while iterator.value() is not None:
        item = iterator.value()
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        expanded[(identity.kind, identity.index, identity.subindex)] = item.isExpanded()
        iterator += 1
    return expanded


@pytest.mark.parametrize('previous_selection', [False, True])
def test_successful_run_all_returns_multiple_games_to_overview(window, previous_selection):
    first, second = board(), board(offset=12)
    base = grids_result(first, second)
    detections = [*base.detections,
                  Detection('game_region', .9, (0, 0, 11, 20)),
                  Detection('game_region', .9, (12, 0, 31, 20))]
    result = RecognitionResult(detections, base.grids,
                               detection_provenance=base.detection_provenance,
                               geometry_provenance=base.geometry_provenance)
    window.recognition_controller.accept_result(result)
    state, tree = window.session.selection, window.result_tree
    cell_results = {
        grid.detection_index: recognition(window.session.frame.image, result, grid, prediction)
        for grid, prediction in zip(result.grids, (first, second))
    }
    outcome = CompleteRecognition(result, 'completed', cell_results=cell_results)
    window.recognition_controller._can_publish_complete = lambda *args: True

    if previous_selection:
        previous = state.snapshot.geometry_id(1)
        tree.setCurrentItem(find_result_item(tree, previous))
    else:
        state.select(None)
        window.result_tree_controller.sync_selection()

    window.content_mode.setCurrentText('Source image')
    window.layer_widgets['boundaries'].setChecked(False)
    window.cell_visible.setChecked(False)

    expanded_before = result_tree_expansion(tree)
    transform_before = window.canvas.transform
    window.recognition_controller.publish_complete(outcome, window.session.frame.image,
                                                   window.pipeline.model_ids(), window.pipeline.numeric_id)

    assert state.selected is None and tree.currentItem() is None
    assert window.visualization_state.scope.detections is None
    assert window.visualization_state.scope.grids is None
    assert tree.currentItem() is None
    assert window.layer_widgets['detections'].isChecked()
    assert window.layer_widgets['numeric'].isChecked()
    assert not window.layer_widgets['boundaries'].isChecked()
    assert not window.cell_visible.isChecked()
    published_cells = {identity.index: value for identity, value in state.cell_results()}
    assert len(published_cells) == 2
    assert all(published_cells[index] is value for index, value in enumerate(cell_results.values()))
    assert window.canvas.transform == transform_before
    expanded_after = result_tree_expansion(tree)
    assert {key: expanded_after[key] for key in expanded_before} == expanded_before

    window.refresh_derived_results()
    window.refresh_snapshot()
    assert state.selected is None and tree.currentItem() is None
    assert window.visualization_state.scope.detections is None
    assert window.visualization_state.scope.grids is None


@pytest.mark.parametrize('status', ['failed', 'no_model', 'no_geometry'])
def test_partial_or_skipped_run_all_retains_existing_selection(window, status):
    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    window.recognition_controller.accept_result(result)
    state, tree = window.session.selection, window.result_tree
    prior = state.snapshot.geometry_id(1)
    tree.setCurrentItem(find_result_item(tree, prior))
    outcome = CompleteRecognition(result, status, error='failed' if status == 'failed' else None)
    window.recognition_controller._can_publish_complete = lambda *args: True
    window.recognition_controller.publish_complete(outcome, window.session.frame.image,
                                                   window.pipeline.model_ids(), window.pipeline.numeric_id)
    fallback = state.snapshot.detection_id(0)
    assert state.selected == fallback
    assert window.result_tree_controller.current_identity() == fallback


def test_pending_policy_keeps_geometry_models_and_both_cell_results(window):
    window.pipeline.cell = SimpleNamespace(
        spec=SimpleNamespace(architecture='test'), metadata={},
        model=SimpleNamespace(parameters=lambda: iter([SimpleNamespace(device='cpu')])),
    )
    boards = board(), board(offset=12)
    result = grids_result(*boards)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    for grid, prediction in zip(result.grids, boards):
        publish(state, recognition(window.session.frame.image, result, grid, prediction))
    retained = state.cell_results()
    assert len(retained) == 2
    pipeline = window.pipeline

    def signatures():
        return [key(pipeline, name, window.settings()) for name in ('yolo', 'phase', 'cell', 'numeric')
                for key in (preparation_key, preparation_request_key)]

    before = signatures()
    selector = window.model_controls.inference_policy
    selector.setCurrentIndex(selector.findData('sparse_tiles'))
    assert window.settings().inference_policy == 'sparse_tiles'
    assert window.session.result is result and pipeline.geometry_is_current(result)
    assert state.cell_results() == retained and signatures() == before
    assert result.geometry_provenance.inference_policy == 'full_tiles'
    assert 'geometry inference method' in window.model_controls.settings_status.text()


def test_two_grid_interaction_and_worker_delivery(app, window):
    first, second = board(), board(offset=12)
    second.visible_predictions[0, 0] = 9
    first.confidence.fill(0.)
    second.confidence.fill(1.)
    result = grids_result(first, second)
    calls = []

    def recognize(image, source, grid):
        calls.append((grid.detection_index, QThread.currentThread() == app.thread()))
        return recognition(image, source, grid, (first, second)[grid.detection_index])

    window.pipeline.recognize_cells = recognize
    controller = window.recognition_controller
    controller.accept_result(result)
    state, tree = window.session.selection, window.result_tree
    inspector = window.inspector_controller.cell_inspector
    a, b = tree.topLevelItem(0).child(0).child(0), tree.topLevelItem(1).child(0).child(0)
    window.actions['cells'].trigger()
    assert window.operations.active
    tree.setCurrentItem(b)
    window.actions['geometry_viewer'].trigger()
    window.content_mode.setCurrentText('Recognized board')
    deliver(app, window.operations)
    a, b = tree.topLevelItem(0).child(0).child(0), tree.topLevelItem(1).child(0).child(0)
    assert tree.currentItem() is b and state.grid() is result.grids[1]
    assert state.cell_result is None and 'not been recognized' in window.model_controls.cell_status.text()
    assert window.canvas.image_size is None and 'unavailable' in window.content_label.text()
    window.actions['cells'].trigger()
    tree.setCurrentItem(a)
    window.actions['geometry_viewer'].trigger()
    assert window.canvas.image_size == (96, 64)
    image_a = window.canvas.source_image
    deliver(app, window.operations)
    a, b = tree.topLevelItem(0).child(0).child(0), tree.topLevelItem(1).child(0).child(0)
    assert calls == [(0, False), (1, False)]
    assert tree.currentItem() is a and window.canvas.source_image is image_a
    assert state.cell_result.board is first and len(state.cell_results()) == 2
    tree.setCurrentItem(b)
    window.actions['geometry_viewer'].trigger()
    assert state.cell_result.board is second and window.canvas.image_size == (96, 64)
    assert window.canvas.source_image.tobytes() != image_a.tobytes()
    assert 'row 0, column 0 · Geometry 2' in inspect(window, 3, 5)
    click(window, 3, 5)
    assert state.grid() is result.grids[1] and state.selected_cell == (0, 0)
    assert '14.25' in inspector.summary.text()
    tree.setCurrentItem(tree.topLevelItem(2))
    assert window.canvas.image_size == (96, 64) and state.selected_cell is None
    assert 'No cell recognition' in inspector.summary.text()
    assert '2 recognized grids' in window.model_controls.cell_status.text()

    tree.setCurrentItem(None)
    window.content_mode.setCurrentText('Source image')
    window.canvas.set_transform(ViewportTransform())
    window.vector_opacity.setValue(0)
    window.annotation_opacity.setValue(0)
    window.cell_visible.setChecked(True)
    window.cell_overlay.setCurrentText('Confidence')
    window.cell_opacity.setValue(100)
    assert window.cell_overlay.isEnabled() and window.cell_opacity.isEnabled()
    pixels = render(window)
    assert tuple(pixels[5, 3, :3]) == (255, 0, 0)
    assert tuple(pixels[5, 15, :3]) == (0, 255, 0)
    assert 'row 1, column 0 · Geometry 1' in inspect(window, 3, 5)
    assert 'row 0, column 1 · Geometry 2' in inspect(window, 16.5, 2)
    window.cell_opacity.setValue(0)
    click(window, 16.5, 2)
    assert tree.currentItem().data(0, Qt.ItemDataRole.UserRole) == state.selected
    assert state.selected_cell == (0, 1)
    assert window.inspector_pages.currentWidget() is inspector and 'invalid extraction' in inspector.summary.text()
    assert window.actions['cells'].isEnabled()
    window.cell_visible.setChecked(False)
    tree.setCurrentItem(None)
    click(window, 3, 5)
    assert tree.currentItem().data(0, Qt.ItemDataRole.UserRole) == state.selected
    assert state.selected_cell == (1, 0)
    assert 'Row 1, column 0' in inspector.summary.text()
    tree.setCurrentItem(a.child(1))
    assert state.selected_cell == (1, 0)
    click(window, 30, 18)
    assert state.selected is state.selected_cell is tree.currentItem() is None
    assert 'No cell recognition' in inspector.summary.text() and not window.actions['cells'].isEnabled()
    assert window.cell_overlay.isEnabled() and len(state.cell_results()) == 2
    window.cell_visible.setChecked(True)
    window.cell_overlay.setCurrentText('Confidence')
    window.cell_opacity.setValue(100)
    assert (render(window) == pixels).all()
    click(window, 3, 5)
    assert state.selected_cell == (1, 0)
    window.content_mode.setCurrentText('Recognized board')
    window.pipeline.unload_cell()
    controller.invalidate_model_results('cell')
    assert not state.cell_results() and window.canvas.image_size is None and state.selected_cell is None
    assert 'No cell recognition' in inspector.summary.text()
    window.pipeline.cell, window.pipeline.cell_id = object(), 4
    for grid, prediction in zip(result.grids, (first, second)):
        publish(state, recognition(window.session.frame.image, result, grid, prediction, model_id=4))
    window.content_mode.setCurrentText('Source image')
    assert window.cell_overlay.isEnabled()
    window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'next'))
    assert window.cell_overlay.isEnabled() and not state.cell_results()
    assert not window.visualization_state.effective('cell')
    assert 'Recognition cell' not in inspect(window, 3, 5)


def test_manual_cell_visibility_edits_survive_grid_changes(window):
    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    window.recognition_controller.accept_result(result)
    state, tree = window.session.selection, window.result_tree
    for grid, prediction in zip(result.grids, (first, second)):
        publish(state, recognition(window.session.frame.image, result, grid, prediction))
    window.refresh_derived_results()
    window.content_mode.setCurrentText('Source image')
    window.cell_visible.setChecked(True)
    a = tree.topLevelItem(0).child(0).child(1)

    tree.setCurrentItem(a)
    assert state.selected == ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 0)
    assert state.grid() is result.grids[0]
    assert window.visualization_state.scope.grids == {0}
    assert window.layer_widgets['boundaries'].isChecked()
    assert window.cell_visible.isChecked()

    window.cell_overlay.setCurrentText('Confidence')
    window.cell_opacity.setValue(73)
    window.layer_widgets['boundaries'].setChecked(False)
    click(window, 3, 2)
    assert state.selected_cell == (0, 0)
    assert not window.layer_widgets['boundaries'].isChecked()
    click(window, 6, 2)
    assert state.selected_cell == (0, 1)
    assert not window.layer_widgets['boundaries'].isChecked()

    click(window, 15, 2)
    assert state.selected == ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 1)
    assert state.grid() is result.grids[1]
    assert state.selected_cell == (0, 0)
    assert window.visualization_state.scope.grids == {1}
    assert not window.layer_widgets['boundaries'].isChecked()
    assert window.cell_visible.isChecked()
    assert window.cell_overlay.currentText() == 'Confidence' and window.cell_opacity.value() == 73



def test_manual_cell_clicks_preserve_layer_preferences(window):
    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    for grid, prediction in zip(result.grids, (first, second)):
        publish(state, recognition(window.session.frame.image, result, grid, prediction))
    window.refresh_derived_results()
    window.content_mode.setCurrentText('Source image')
    window.layer_widgets['boundaries'].setChecked(False)
    window.cell_visible.setChecked(False)
    manual_layers = window.layers()
    manual_cell_visibility = window.cell_visible.isChecked()

    click(window, 3, 2)
    assert state.selected == ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 0)
    assert state.grid() is result.grids[0]
    assert window.layers() == manual_layers and window.cell_visible.isChecked() == manual_cell_visibility
    click(window, 15, 2)
    assert state.selected == ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 1)
    assert state.grid() is result.grids[1]
    assert window.layers() == manual_layers and window.cell_visible.isChecked() == manual_cell_visibility


def test_cell_inspection_hides_recognition_labels(window):
    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    window.refresh_derived_results()
    window.content_mode.setCurrentText('Source image')

    geometry = state.snapshot.geometry_id(0)
    cell = ResultId(geometry.snapshot, 'cell', 0)
    labels = {geometry, state.snapshot.detection_id(0)}

    def recognition_annotations():
        window.canvas.grab()
        return {hit.identity for hit in window.canvas._painted_annotations
                if hit.identity.kind in ('detection', 'geometry')}

    tree = window.result_tree
    tree.setCurrentItem(find_result_item(tree, geometry))
    assert recognition_annotations() == labels
    timer = state.snapshot.detection_id(1)
    tree.setCurrentItem(find_result_item(tree, timer))
    assert window.visualization_state.effective('boundaries')
    assert recognition_annotations() == {timer}

    tree.setCurrentItem(find_result_item(tree, cell))
    assert state.selected_cell is None
    assert recognition_annotations() == set()
    click(window, 3, 2)
    assert state.selected_cell == (0, 0)
    assert recognition_annotations() == set()
    assert all(window.layer_widgets[key].isChecked()
               for key in ('detections', 'detection_labels', 'boundaries'))
    tree.setCurrentItem(find_result_item(tree, geometry))
    assert recognition_annotations() == labels


def test_numeric_attachment_follows_contextual_detection_label_visibility(app, window, monkeypatch):
    from dataclasses import replace

    from recognition_lab.viewer import visualization_scope
    from tests.integration.test_numeric_inspection import result_for

    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    crop = Image.new('RGB', (8, 4))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 42
    result.detection_provenance = DetectionProvenance('auto', 'cpu', None, window.pipeline.yolo_id, 640, .25)
    state.numeric_results[1] = replace(result_for(crop, result, 1, '123', crop),
                                       source_image=window.session.frame.image,
                                       source_result=result, model_id=window.pipeline.numeric_id)

    resolve = visualization_scope.resolve_visualization

    def scope_with_eligible_timer(snapshot, identity, **kwargs):
        scope = resolve(snapshot, identity, **kwargs)
        # Cell selection normally scopes to its grid. Retain a current timer
        # label to exercise attachment under contextual suppression.
        if identity is not None and identity.kind == 'cell':
            return replace(scope, detections=scope.detections | {1})
        return scope

    monkeypatch.setattr(visualization_scope, 'resolve_visualization', scope_with_eligible_timer)
    window.refresh_derived_results()
    window.content_mode.setCurrentText('Source image')
    window.layer_widgets['numeric'].setChecked(True)
    window.layer_widgets['detection_labels'].setChecked(True)
    window.layer_widgets['boundaries'].setChecked(False)
    window.show()
    app.processEvents()
    window.canvas.set_transform(ViewportTransform(20, 8, 8))

    snapshot = state.snapshot
    detection = snapshot.detection_id(1)
    numeric = ResultId(detection.snapshot, 'numeric', 1)
    cell = ResultId(detection.snapshot, 'cell', 0)

    def annotation_hits(selection):
        state.select(selection)
        window.result_tree_controller.sync_selection()
        window.redraw()
        window.canvas.grab()
        return {hit.identity: hit for hit in window.canvas._painted_annotations}

    visible = annotation_hits(detection)
    assert set(visible) == {detection, numeric}
    _, top, _, bottom = visible[numeric].bounds
    assert top <= result.detections[1].box[3] <= bottom

    suppressed = annotation_hits(cell)
    assert set(suppressed) == {numeric}
    assert window.layer_widgets['detection_labels'].isChecked()
    left, top, right, bottom = suppressed[numeric].bounds
    assert top <= result.detections[1].box[1] <= bottom
    transform = window.canvas.transform
    point = transform.to_viewport((left + right) / 2, (top + bottom) / 2)
    assert window.canvas.annotation_at(snapshot, point) == suppressed[numeric]
    left, top, right, bottom = visible[numeric].bounds
    old_point = transform.to_viewport((left + right) / 2, (top + bottom) / 2)
    assert window.canvas.annotation_at(snapshot, old_point) is None


def test_overlap_uses_last_drawn_geometry_regardless_of_publication_order(window):
    lower, upper = board(), board(offset=3)
    lower.confidence.fill(0.)
    upper.confidence.fill(1.)
    result = grids_result(lower, upper)
    result.grids[1].detection_index = 0
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    for index, prediction in [(1, upper), (0, lower)]:
        publish(state, recognition(window.session.frame.image, result, result.grids[index], prediction))
    window.canvas.set_transform(ViewportTransform())
    window.vector_opacity.setValue(0)
    window.annotation_opacity.setValue(0)
    window.cell_visible.setChecked(True)
    window.cell_overlay.setCurrentText('Confidence')
    window.cell_opacity.setValue(100)
    assert tuple(render(window)[5, 6, :3]) == (0, 255, 0)
    assert 'row 1, column 0 · Geometry 2' in inspect(window, 6, 5)
    window.vector_opacity.setValue(100)
    window.annotation_opacity.setValue(100)
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(6, 5))
    assert state.selected == ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 1)
    assert state.grid() is result.grids[1] and state.selected_cell == (1, 0)
    assert window.result_tree.currentItem().data(0, Qt.ItemDataRole.UserRole) == state.selected


def test_release_resolves_current_cells_after_replacement(window):
    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    controller = window.recognition_controller
    controller.accept_result(result)
    image = window.session.frame.image
    state = window.session.selection
    publish(state, recognition(image, result, result.grids[0], first))
    window.canvas.set_transform(ViewportTransform())
    window.vector_opacity.setValue(0)
    window.annotation_opacity.setValue(0)
    position = QPoint(3, 5)
    QTest.mousePress(window.canvas, Qt.MouseButton.LeftButton, pos=position)
    state.clear_cell_result(state.snapshot.geometry_id(0))
    publish(state, recognition(image, result, result.grids[1], second))
    window.refresh_derived_results()
    QTest.mouseRelease(window.canvas, Qt.MouseButton.LeftButton, pos=position)
    assert state.selected == state.snapshot.detection_id(0) and state.selected_cell is None
    assert len(state.cell_results()) == 1
    QTest.mousePress(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(15, 5))
    controller.accept_result(grids_result(first))
    QTest.mouseRelease(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(15, 5))
    assert state.selected == state.snapshot.detection_id(0) and state.selected_cell is None


def test_refresh_selection_gestures_and_independent_inspection(window):
    prediction = board()
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    value = publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    window.refresh_selection()
    window.canvas.set_transform(ViewportTransform())
    action = window.actions['select_cells']
    assert action.isEnabled() and not action.isChecked()
    action.trigger()
    assert action.isChecked()
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(3, 2))
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.ShiftModifier, QPoint(6, 5))
    cell_identity = ResultId(state.snapshot.detection_id(0).snapshot, 'cell', 0)
    assert state.selected == cell_identity and state.grid() is result.grids[0]
    assert state.refresh_cells == ((0, 0), (0, 1), (1, 0), (1, 1))
    assert state.selected_cell == (1, 1) and state.cell_result is value
    assert window.refresh_selection_label.text() == '4 selected'
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(3, 2))
    assert state.selected == cell_identity and state.grid() is result.grids[0]
    assert state.refresh_cells == ((0, 1), (1, 0), (1, 1))
    action.trigger()
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, pos=QPoint(9, 5))
    assert state.selected_cell == (1, 2) and len(state.refresh_cells) == 3
    window.actions['clear_refresh_cells'].trigger()
    assert state.refresh_cells == () and state.selected_cell == (1, 2)
    assert window.refresh_selection_label.text() == '0 selected'
    action.trigger()
    click(window, 3, 2)
    window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'next'))
    assert not action.isChecked() and not action.isEnabled() and state.refresh_cells == ()


def test_update_selected_action_requires_full_result_and_selection(window, app):
    from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
    from cell_recognition.models import ModelSpec, create_model

    spec = ModelSpec()
    window.pipeline.cell = LoadedModel(create_model(spec), spec, {'extraction_implementation': TORCH_EXTRACTOR})
    window.recognition_controller.accept_result(grids_result(board()))
    action = window.actions['incremental_cells']
    assert action.text() == 'Update selected cells'
    assert not action.isEnabled() and 'Recognize cells' in action.toolTip()
    window.actions['cells'].trigger()
    deliver(app, window.operations)
    state = window.session.selection
    session = state.cell_result.incremental_session
    assert session is not None and not action.isEnabled()
    state.select_refresh_cell(0, 1)
    window.refresh_selection()
    assert action.isEnabled()
    action.trigger()
    deliver(app, window.operations)
    assert state.cell_result.incremental_session is session
    work = state.cell_result.board.incremental_workload
    assert work.extracted_slots == work.compared_slots == 1 and work.encoded_slots == 0
    assert state.refresh_cells == ((0, 1),)
    window.actions['clear_refresh_cells'].trigger()
    assert not action.isEnabled()


def test_cell_inspection_paints_fills_outlines_geometry_and_selection_in_order(window, monkeypatch):
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency
    from recognition_lab.inspection.boundary_inspection import BoundaryOverlay
    from recognition_lab.viewer.rendering import COLORS, DETECTION_COLORS
    from recognition_lab.viewer.solver_visualization import GUESS_COLOR, probability_color

    prediction = board()
    prediction.visible_predictions[0, (0, 2)] = VISIBLE_CLASSES.index('hidden')
    result = grids_result(prediction)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    value = publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    analysis = SimpleNamespace(
        method=AnalysisMethod.LOCAL_PROBABILITY, status=AnalysisStatus.COMPLETE,
        consistency=Consistency.CONSISTENT, safe=(), mines=(), unresolved=((0, 0), (0, 2)),
        probabilities=(((0, 0), .2), ((0, 2), .3)),
    )
    state.current_numeric_result = lambda index, *_: (
        SimpleNamespace(inference=SimpleNamespace(text='123')) if index == 1 else None)
    diagnostic_box, selected_box = (1, 2, 9, 10), (2, 2, 9, 9)
    overlay = BoundaryOverlay(((diagnostic_box, False), (selected_box, True)),
                              (((1, 2, 9, 2), 'consensus'),))
    monkeypatch.setattr(window.diagnostics_panel, 'boundary_overlay', lambda *_: overlay)
    window.canvas.set_transform(ViewportTransform())
    click(window, 3, 2)
    state.select_refresh_cell(0, 0)
    solver_result = SimpleNamespace(request=SimpleNamespace(recognition=value, identity=state.geometry_id()), analysis=analysis)
    monkeypatch.setattr(window.solver_controller, 'results', lambda: ((solver_result.request.identity, solver_result),))
    for key in ('cell', 'solver', 'detections', 'detection_labels', 'numeric',
                'boundaries', 'tiles'):
        window.visualization_state.widgets[key].setChecked(True)
    window.cell_overlay.setCurrentText('Predicted states')
    window.cell_opacity.setValue(100)
    window.solver_probability_labels.setChecked(True)
    window.redraw()

    class Canvas:
        def __init__(self):
            self.surface = skia.Surface(32, 20)
            self.target = self.surface.getCanvas()
            self.calls = []

        def __getattr__(self, name):
            return getattr(self.target, name)

        def drawRect(self, rect, paint):
            kind = 'stroke' if paint.getStyle() == skia.Paint.kStroke_Style else 'fill'
            self.calls.append((kind, paint.getColor(), tuple(rect)))
            self.target.drawRect(rect, paint)

        def drawLine(self, x1, y1, x2, y2, paint):
            self.calls.append(('line', paint.getColor(), (x1, y1, x2, y2)))
            self.target.drawLine(x1, y1, x2, y2, paint)

        def drawString(self, text, *args):
            self.calls.append(('text', text, None))
            self.target.drawString(text, *args)

    def paint():
        canvas = Canvas()
        window.canvas.visualization(canvas, 40, 1)
        return canvas.calls

    calls = paint()
    inspection = ('stroke', DETECTION_COLORS['timer'], result.detections[1].box)
    detection = ('stroke', DETECTION_COLORS['grid'], result.detections[0].box)
    assert calls.count(detection) == 1
    ordered = (
        ('fill', 0xff202329, (2.25, 1.5, 4.5, 3.25)),
        ('fill', probability_color(.2), (2.25, 1.5, 4.5, 3.25)),
        inspection,
        ('stroke', GUESS_COLOR, (2.25, 1.5, 4.5, 3.25)),
        detection,
        ('stroke', 0xff72aaff, diagnostic_box),
        ('line', 0xff38d9ed, (1, 2, 9, 2)),
        ('line', COLORS['accepted'], (2.25, 1.5, 2.25, 8.75)),
        ('text', 'H', None),
        ('text', '20%', None),
        ('line', 0xffffffff, (2, 2, 2.25, 2)),
        ('stroke', 0xffffffff, (2.25, 1.5, 4.5, 3.25)),
    )
    indices = [calls.index(call) for call in ordered]
    assert indices == sorted(indices)
    cell_fills = [i for i, (kind, color, _) in enumerate(calls)
                  if kind == 'fill' and color in (0xff202329, 0xff702a83)]
    solver_fills = [i for i, (kind, color, _) in enumerate(calls)
                    if kind == 'fill' and color in (probability_color(.2), probability_color(.3))]
    assert max(cell_fills) < min(solver_fills) <= max(solver_fills) < indices[2]

    assert window.layer_widgets['numeric'].isEnabled()
    assert window.layer_widgets['tiles'].isEnabled()
    assert not window.visualization_state.effective('numeric')
    assert not window.visualization_state.effective('tiles')
    assert ('text', 'grid 0.90', None) not in calls
    assert ('text', '123', None) not in calls
    assert not any(kind == 'text' and text.startswith('Obs ') for kind, text, _ in calls)
    window.solver_overlay.setChecked(False)
    window.cell_visible.setChecked(False)
    window.layer_widgets['detections'].setChecked(False)
    window.layer_widgets['detection_labels'].setChecked(False)
    window.layer_widgets['boundaries'].setChecked(False)
    calls = paint()
    for call in (*ordered[:2], ordered[3], *ordered[8:10]):
        assert call not in calls
    assert ordered[7] not in calls
    assert inspection not in calls
    assert ordered[-1] in calls

    window.layer_widgets['numeric'].setChecked(True)
    calls = paint()
    assert ('text', '123', None) not in calls
    window.result_tree.setCurrentItem(None)
    assert ('text', '123', None) in paint()


def annotation_point(window, identity, cell=None):
    # QWidget.grab forces an actual paint, including when the test window is hidden.
    window.canvas.grab()
    target, = [hit for hit in window.canvas._painted_annotations
               if hit.identity == identity and hit.cell == cell]
    left, top, right, bottom = target.bounds
    return (left + right) / 2, (top + bottom) / 2


def test_annotation_positions_and_hits_use_fixed_adaptive_placement(app, window):
    window.set_frame(Frame(np.zeros((200, 200, 3), np.uint8), None, 'test'))
    result = RecognitionResult([
        Detection('grid', .9, (20, 60, 50, 80)),
        Detection('grid', .8, (20, 60, 50, 80)),
    ])
    window.recognition_controller.accept_result(result)
    window.result_tree.setCurrentItem(None)
    window.layer_widgets['detections'].setChecked(True)
    window.show()
    app.processEvents()
    transform = ViewportTransform(1, 8, 8)
    window.canvas.set_transform(transform)
    snapshot = window.session.selection.snapshot
    second = snapshot.detection_id(1)

    def hit(point):
        return window.canvas.annotation_at(snapshot, transform.to_viewport(*point))

    displaced = annotation_point(window, second)
    assert hit(displaced).identity == second

    window.layer_widgets['detections'].setChecked(False)
    assert annotation_point(window, second) == displaced
    assert hit(displaced).identity == second
    click(window, *displaced)
    assert window.session.selection.selected == second
    assert window.canvas.transform == transform
    assert window.session.selection.snapshot is snapshot
    assert window.session.result is result


def test_zoom_rebuilds_hits_for_repositioned_annotations(app, window):
    window.set_frame(Frame(np.zeros((200, 280, 3), dtype=np.uint8), None, 'test'))
    result = RecognitionResult([
        Detection('grid', .9, (20, 115, 80, 160)),
        Detection('timer', .8, (60, 140, 180, 160)),
    ])
    window.recognition_controller.accept_result(result)
    window.result_tree.setCurrentItem(None)
    window.layer_widgets['detection_labels'].setChecked(True)
    window.show()
    app.processEvents()
    snapshot = window.session.selection.snapshot
    second = snapshot.detection_id(1)
    near = ViewportTransform(1, 8, 8)
    far = ViewportTransform(.25, 8, 8)
    window.annotation_overlap_opacity.setValue(0)

    def hit_at_annotation(transform):
        window.canvas.set_transform(transform)
        point = annotation_point(window, second)
        assert window.canvas.annotation_at(snapshot, transform.to_viewport(*point)).identity == second
        return point

    displaced = hit_at_annotation(far)
    preferred = hit_at_annotation(near)
    assert displaced[1] > 140 > preferred[1]
    assert hit_at_annotation(far) == displaced


def test_source_labels_select_displaced_detections_and_numeric_results(window):
    from recognition_lab.recognition.results import Detection
    from tests.integration.test_numeric_inspection import result_for
    from dataclasses import replace

    prediction = board()
    prediction.y_edges[-1] = 15
    result = grids_result(prediction)
    result.detections.append(Detection('reset_button', .9, (3.5, 6, 5, 7)))
    window.recognition_controller.accept_result(result)
    window.result_tree.setCurrentItem(None)
    state = window.session.selection
    publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
    crop = Image.new('RGB', (8, 4))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 42
    result.detection_provenance = DetectionProvenance('auto', 'cpu', None, window.pipeline.yolo_id, 640, .25)
    state.numeric_results[1] = replace(result_for(crop, result, 1, '123', crop),
                                       source_image=window.session.frame.image,
                                       source_result=result, model_id=window.pipeline.numeric_id)
    window.layer_widgets['detections'].setChecked(True)
    window.layer_widgets['numeric'].setChecked(True)
    window.layer_widgets['boundaries'].setChecked(False)
    window.cell_visible.setChecked(False)
    window.canvas.set_transform(ViewportTransform(10, 10, 24))
    window.refresh_selection()

    reset = state.snapshot.detection_id(2)
    x, y = annotation_point(window, reset)
    x = 4.25  # Left side of the displaced label, over a recognized cell.
    assert prediction.y_edges[1] < y < prediction.y_edges[-1]
    click(window, x, y)
    assert state.selected == reset and state.selected_cell is None
    assert window.result_tree_controller.current_identity() == reset

    _, y = annotation_point(window, reset)
    window.layer_widgets['detections'].setChecked(False)
    window.layer_widgets['detection_labels'].setChecked(False)
    assert window.canvas.annotation_at(state.snapshot, window.canvas.transform.to_viewport(x, y)) is None
    window.canvas.grab()
    click(window, x, y)
    assert state.selected.kind == 'cell' and state.selected_cell[0] == 1
    window.result_tree.setCurrentItem(None)
    click(window, 1, 13)
    timer = state.snapshot.detection_id(1)
    assert state.selected == timer
    numeric = ResultId(timer.snapshot, 'numeric', 1)
    x, y = annotation_point(window, numeric)
    numeric_hit = next(hit for hit in window.canvas._painted_annotations if hit.identity == numeric)
    assert numeric_hit.bounds[1] <= result.detections[1].box[1] <= numeric_hit.bounds[3]
    click(window, x, y)
    assert state.selected == numeric
    assert window.result_tree_controller.current_identity() == numeric
    assert state.resolve() is state.numeric_results[1]

    window.result_tree.setCurrentItem(None)
    window.layer_widgets['boundaries'].setChecked(True)
    geometry = state.snapshot.geometry_id(0)
    x, y = annotation_point(window, geometry)
    click(window, x, y)
    assert state.selected == geometry
    assert window.result_tree_controller.current_identity() == geometry
    x, y = annotation_point(window, geometry)
    transform = window.canvas.transform
    snapshot = state.snapshot
    window.annotation_opacity.setValue(0)
    window.canvas.grab()
    assert window.canvas.transform == transform
    assert window.session.selection.snapshot is snapshot and not window.operations.active
    assert window.canvas.annotation_at(state.snapshot, window.canvas.transform.to_viewport(x, y)) is None
    click(window, x, y)
    assert state.selected is None


def test_numeric_anchor_switch_preserves_attachment_zoom_and_hit_testing(app, window):
    from dataclasses import replace
    from tests.integration.test_numeric_inspection import result_for

    image = np.zeros((160, 200, 3), np.uint8)
    window.set_frame(Frame(image, None, 'test'))
    result = RecognitionResult([Detection('timer', .9, (40, 50, 80, 70))])
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    crop = Image.new('RGB', (8, 4))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 42
    result.detection_provenance = DetectionProvenance('auto', 'cpu', None, window.pipeline.yolo_id, 640, .25)
    state.numeric_results[0] = replace(result_for(crop, result, 0, '001', crop),
                                       source_image=window.session.frame.image,
                                       source_result=result, model_id=window.pipeline.numeric_id)
    window.layer_widgets['numeric'].setChecked(True)
    window.layer_widgets['detections'].setChecked(False)
    window.layer_widgets['detection_labels'].setChecked(True)
    window.show()
    app.processEvents()
    snapshot = state.snapshot
    identity = ResultId(snapshot.detection_id(0).snapshot, 'numeric', 0)

    def hit_and_bounds(transform):
        window.canvas.set_transform(transform)
        point = annotation_point(window, identity)
        annotation = next(hit for hit in window.canvas._painted_annotations if hit.identity == identity)
        assert window.canvas.annotation_at(snapshot, transform.to_viewport(*point)).identity == identity
        return point, annotation.bounds

    _, bottom_hit_bounds = hit_and_bounds(ViewportTransform(1, 8, 8))
    assert bottom_hit_bounds[1] <= 70
    assert bottom_hit_bounds[3] >= 70
    _, zoomed_hit_bounds = hit_and_bounds(ViewportTransform(2, 8, 8))
    assert zoomed_hit_bounds[1] <= 70 <= zoomed_hit_bounds[3]
    window.layer_widgets['detection_labels'].setChecked(False)
    _, top_hit_bounds = hit_and_bounds(ViewportTransform(2, 8, 8))
    assert top_hit_bounds[1] <= 50 <= top_hit_bounds[3]
    window.layer_widgets['detections'].setChecked(True)
    hit_and_bounds(ViewportTransform(2, 8, 8))


def test_numeric_source_collision_displaces_down_from_preferred_edge(app, window):
    from dataclasses import replace
    from tests.integration.test_numeric_inspection import result_for

    window.set_frame(Frame(np.zeros((140, 200, 3), np.uint8), None, 'test'))
    result = RecognitionResult([Detection('timer', .9, (40, 50, 80, 70)),
                               Detection('timer', .8, (40, 50, 80, 70))])
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    crop = Image.new('RGB', (8, 4))
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 42
    result.detection_provenance = DetectionProvenance('auto', 'cpu', None, window.pipeline.yolo_id, 640, .25)
    for index in range(2):
        numeric = replace(result_for(crop, result, index, f'00{index}', crop),
                          source_image=window.session.frame.image, source_result=result,
                          model_id=window.pipeline.numeric_id)
        state.numeric_results[index] = numeric
    window.layer_widgets['numeric'].setChecked(True)
    window.layer_widgets['detection_labels'].setChecked(False)
    window.show()
    app.processEvents()
    window.canvas.grab()
    first = next(hit for hit in window.canvas._painted_annotations
                 if hit.identity.kind == 'numeric' and hit.identity.index == 0)
    second = next(hit for hit in window.canvas._painted_annotations
                  if hit.identity.kind == 'numeric' and hit.identity.index == 1)
    assert first.bounds[1] <= 50 <= first.bounds[3]
    assert second.bounds[1] >= first.bounds[3]


def test_observation_label_tracks_view_scope_and_snapshot(app, window):
    from tests.support.observations import example, nodes

    window.set_frame(Frame(np.zeros((200, 200, 3), np.uint8), None, 'test'))
    result, _, _ = example()
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    observation = nodes(state.snapshot)['observations'].children[1].id
    initial = nodes(state.snapshot)['observations'].children[0].id
    window.show()
    app.processEvents()
    window.canvas.set_transform(ViewportTransform(1, 35, 20))
    for key in ('tiles', 'initial_tiles', 'retry_tiles'):
        window.layer_widgets[key].setChecked(True)
    x, y = annotation_point(window, observation)
    assert y < 80
    click(window, x, y)
    assert state.selected == observation
    assert window.result_tree_controller.current_identity() == observation

    window.canvas.grab()
    assert initial not in [item.identity for item in window.canvas._painted_annotations]
    before = annotation_point(window, observation)
    window.canvas.set_transform(ViewportTransform(1.75, -34, -36))
    assert window.canvas.annotation_at(state.snapshot, window.canvas.transform.to_viewport(*before)) is None
    old_size = window.canvas.size()
    window.resize(window.width() + 70, window.height() + 50)
    app.processEvents()
    assert window.canvas.size() != old_size
    after = annotation_point(window, observation)
    assert after != before
    point = window.canvas.transform.to_viewport(*after)
    hit = window.canvas.annotation_at(state.snapshot, point)
    assert hit is not None and hit.identity == observation

    # Even a replacement between the last paint and redraw invalidates snapshot IDs.
    state.replace(result)
    assert window.canvas.annotation_at(state.snapshot, point) is None
    window.refresh_snapshot()


def test_cell_and_solver_annotations_follow_paint_order_on_overlapping_grids(window, monkeypatch):
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

    first, second = board(), board()
    first.visible_predictions[1, 1] = second.visible_predictions[1, 1] = VISIBLE_CLASSES.index('hidden')
    result = grids_result(first, second)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    for grid, prediction in zip(result.grids, (first, second)):
        publish(state, recognition(window.session.frame.image, result, grid, prediction))
    owner = state.snapshot.geometry_id(0)
    state.select(owner)
    analysis = SimpleNamespace(
        method=AnalysisMethod.LOCAL_PROBABILITY, status=AnalysisStatus.COMPLETE,
        consistency=Consistency.CONSISTENT, safe=(), mines=(), unresolved=((1, 1),),
        probabilities=(((1, 1), .5),), nodes=0, search_calls=0,
    )
    request = SimpleNamespace(identity=owner, recognition=state.cell_result)
    window.result_tree.setCurrentItem(None)
    solver = SimpleNamespace(request=request, analysis=analysis, duration_ms=1.)
    monkeypatch.setattr(window.solver_controller, 'results', lambda: ((solver.request.identity, solver),))
    window.cell_visible.setChecked(True)
    window.cell_overlay.setCurrentText('Predicted states')
    window.solver_overlay.setChecked(True)
    window.solver_probability_labels.setChecked(True)
    window.canvas.set_transform(ViewportTransform(20, 5, 5))
    window.refresh_selection()
    window.annotation_opacity.setValue(0)
    window.annotation_overlap_opacity.setValue(0)

    first_cell = ResultId(owner.snapshot, 'cell', 0)
    second_cell = ResultId(owner.snapshot, 'cell', 1)
    slot = (1, 1)
    x, y = annotation_point(window, second_cell, slot)
    point = window.canvas.transform.to_viewport(x, y)
    assert window.canvas.annotation_at(state.snapshot, point).identity == first_cell
    click(window, x, y)
    assert state.selected == first_cell and state.selected_cell == slot
    assert window.result_tree_controller.current_identity() == first_cell
    assert window.inspector_pages.currentWidget() is window.inspector_controller.cell_inspector

    window.solver_probability_labels.setChecked(False)
    window.result_tree.setCurrentItem(None)
    x, y = annotation_point(window, second_cell, slot)
    assert window.canvas.annotation_at(state.snapshot, window.canvas.transform.to_viewport(x, y)).identity == second_cell
    click(window, x, y)
    assert state.selected == second_cell and state.selected_cell == slot


def test_detection_boxes_and_active_selection_in_both_viewer_spaces(window):
    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    image = window.session.frame.image
    publish(state, recognition(image, result, result.grids[0], first))

    class Canvas:
        def __init__(self):
            self.lines = []
            self.rectangles = []
            self.rectangle_paints = []

        def drawLine(self, x1, y1, x2, y2, paint):
            self.lines.append(((x1, y1, x2, y2), paint.getColor(), paint.getStrokeWidth()))

        def drawRect(self, rect, paint):
            assert paint.getStyle() == skia.Paint.kStroke_Style
            self.rectangles.append(tuple(rect))
            self.rectangle_paints.append((paint.getColor(), paint.getStrokeWidth()))

    def paint():
        canvas = Canvas()
        window.canvas.visualization(canvas, 4, 2)
        return canvas

    window.content_mode.setCurrentText('Source image')
    for checkbox in window.visualization_state.widgets.values():
        checkbox.setChecked(False)
    window.annotation_opacity.setValue(0)
    window.vector_opacity.setValue(0)
    window.stroke_width.setValue(7)
    first_lines = [
        (2.25, 1.5, 2.25, 8.75), (4.5, 1.5, 4.5, 8.75),
        (8.25, 1.5, 8.25, 8.75), (9.5, 1.5, 9.5, 8.75),
        (2.25, 1.5, 9.5, 1.5), (2.25, 3.25, 9.5, 3.25), (2.25, 8.75, 9.5, 8.75),
    ]
    boxes = window.layer_widgets['detections']
    assert not paint().rectangles and not paint().lines
    boxes.setChecked(True)
    thin_paints = [(0xff1683c7, .25), (0xff1683c7, .25), (0xff8a5abd, .25)]
    canvas = paint()
    assert canvas.rectangles[:3] == [d.box for d in result.detections]
    assert canvas.rectangle_paints[:3] == thin_paints
    assert not canvas.lines

    publish(state, recognition(image, result, result.grids[1], second))
    state.select(state.snapshot.geometry_id(0))
    window.refresh_snapshot()
    window.content_mode.setCurrentText('Source image')
    assert window.visualization_state.scope.grids == {0}
    window.vector_opacity.setValue(100)
    window.stroke_mode.setCurrentIndex(window.stroke_mode.findData('image'))
    window.stroke_width.setValue(3)
    canvas = paint()
    from recognition_lab.viewer.rendering import COLORS

    crop = result.grids[0].crop.box
    assert canvas.rectangles == [*(result.detections[i].box for i in (1, 2, 0)), crop]
    assert canvas.rectangle_paints == [*thin_paints[1:], (0xff1683c7, 2), (COLORS['accepted'], 3)]
    assert not canvas.lines

    window.layer_widgets['boundaries'].setChecked(True)
    both_grids = first_lines + [(x1 + 12, y1, x2 + 12, y2) for x1, y1, x2, y2 in first_lines]
    assert [segment for segment, color, _ in paint().lines if color == 0xff34d17b] == both_grids
    window.layer_widgets['boundaries'].setChecked(False)

    hover = inspect(window, 16.5, 2)
    assert 'Recognition cell row 0, column 1 · Geometry 2' in hover
    boxes.setChecked(False)
    assert paint().rectangles == [crop] and not paint().lines
    assert inspect(window, 16.5, 2) == hover
    click(window, 16.5, 2)
    assert state.geometry_id() == state.snapshot.geometry_id(1) and state.selected_cell == (0, 1)
    assert paint().rectangles.count((16.5, 1.5, 20.25, 3.25)) == 2

    click(window, 4, 14)
    timer = state.snapshot.detection_id(2)
    assert state.selected == timer and state.selected_cell is None
    assert any(color == 0xffffffff for _, color, _ in paint().lines)
    window.navigate_result(timer)
    assert state.selected == timer and window.viewer_content.kind == 'source'

    click(window, 16.5, 2)
    window.content_mode.setCurrentText('Recognized board')
    boxes.setChecked(True)
    canvas = paint()
    assert not canvas.lines
    assert canvas.rectangles == [(32, 0, 64, 32)] * 2
    click(window, 32, 32)
    assert state.selected_cell == (1, 1)
    assert paint().rectangles.count((32, 32, 64, 64)) == 2


@pytest.mark.parametrize('counter_name', ['timer', 'mine_counter'])
def test_geometry_layers_are_independent_of_selection_and_each_other(window, counter_name):
    from recognition_lab.viewer.rendering import COLORS

    first, second = board(), board(offset=12)
    result = grids_result(first, second)
    result.detections[-1] = Detection(counter_name, .8, (0, 12, 8, 16))
    window.recognition_controller.accept_result(result)
    state = window.session.selection
    publish(state, recognition(window.session.frame.image, result, result.grids[1], second))
    boundaries = window.layer_widgets['boundaries']
    centers = window.layer_widgets['centers']

    class Canvas:
        def __init__(self):
            self.geometry = []

        def drawLine(self, x1, y1, x2, y2, paint):
            if paint.getColor() == COLORS['accepted']:
                self.geometry.append(((x1, y1, x2, y2), paint.getStrokeWidth()))

        def drawRect(self, rect, paint):
            pass

        def drawString(self, *args):
            pass

    def geometry():
        canvas = Canvas()
        window.canvas.visualization(canvas, 16, 1)
        return canvas.geometry

    def check_layers(expected_boundaries, expected_centers):
        assert boundaries.isEnabled() and centers.isEnabled()
        boundaries.setChecked(True)
        centers.setChecked(False)
        lines = geometry()
        assert len(lines) == expected_boundaries
        centers.setChecked(True)
        boundaries.setChecked(False)
        markers = geometry()
        assert len(markers) == expected_centers
        for (x1, y1, x2, y2), width in markers:
            assert abs(x2 - x1) + abs(y2 - y1) == 13 / 16
            assert width == 3 / 16
        boundaries.setChecked(True)
        assert len(geometry()) == expected_boundaries + expected_centers
        boundaries.setChecked(False)
        centers.setChecked(False)
        assert geometry() == []
        return lines

    window.content_mode.setCurrentText('Source image')
    counter = state.snapshot.detection_id(2)
    window.result_tree.setCurrentItem(find_result_item(window.result_tree, counter))
    assert window.visualization_state.scope.grids == frozenset()
    lines = check_layers(14, 24)
    assert ((2.25, 1.5, 2.25, 8.75), 1 / 16) in lines
    assert ((14.25, 1.5, 14.25, 8.75), 1 / 16) in lines
    boundaries.setChecked(True)
    centers.setChecked(True)
    window.canvas.grab()
    assert [hit.identity for hit in window.canvas._painted_annotations] == [counter]

    window.result_tree.setCurrentItem(find_result_item(window.result_tree, state.snapshot.geometry_id(1)))
    window.actions['geometry_viewer'].trigger()
    window.content_mode.setCurrentText('Recognized board')
    assert window.viewer_content.kind == 'board'
    lines = check_layers(7, 12)
    assert ((32, 0, 32, 64), 1 / 16) in lines
    assert ((0, 32, 96, 32), 1 / 16) in lines


def test_cell_and_solver_layers_follow_displayed_boards(window, monkeypatch):
    from cell_recognition.labels import VISIBLE_CLASSES
    from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

    from recognition_lab.solver_controller import SolverRequest, SolverResult
    from recognition_lab.viewer.cell_visualization import CONFIDENCE_LEGEND, STATE_LEGEND
    from recognition_lab.viewer.solver_visualization import probability_color

    boards = board(), board(offset=12)
    result = grids_result(*boards)
    result.detections.append(Detection('mine_counter', .8, (12, 12, 20, 16)))
    window.recognition_controller.accept_result(result)
    selection = window.session.selection
    controller = window.solver_controller
    identities = [selection.snapshot.geometry_id(i) for i in range(2)]
    for i, (identity, prediction) in enumerate(zip(identities, boards)):
        prediction.visible_predictions[0, 0] = VISIBLE_CLASSES.index('hidden')
        prediction.confidence.fill(i)
        value = publish(selection, recognition(window.session.frame.image, result, result.grids[i], prediction))
        request = SolverRequest(identity, value, window.session.generation, controller.revision,
                                selection.cell_version(identity), controller.settings())
        method = (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY)[i]
        cell = (0, 0)
        analysis = SimpleNamespace(method=method, status=AnalysisStatus.COMPLETE,
                                   consistency=Consistency.CONSISTENT, safe=(), mines=(),
                                   unresolved=(cell,), probabilities=((cell, (.2, .4)[i]),),
                                   nodes=0, search_calls=0)
        controller._results[identity] = SolverResult(request, analysis, 1)
    analyses = dict(controller._results)
    monkeypatch.setattr(window.operations, 'start_worker', lambda *a, **k: pytest.fail('Selection started a worker'))

    class Canvas:
        def __init__(self):
            self.surface = skia.Surface(120, 80)
            self.rects = []
            self.labels = []

        def __getattr__(self, name):
            return getattr(self.surface.getCanvas(), name)

        def drawRect(self, rect, paint):
            self.rects.append((tuple(rect), paint.getColor()))

        def drawString(self, text, *args):
            self.labels.append(text)

    def paint():
        canvas = Canvas()
        window.canvas.visualization(canvas, 40, 1)
        assert controller._results == analyses
        return canvas

    def select(identity):
        window.result_tree.setCurrentItem(find_result_item(window.result_tree, identity))
        assert window.visualization_state.availability['cell']
        assert window.visualization_state.availability['solver']

    for checkbox in window.layer_widgets.values():
        checkbox.setChecked(False)
    window.content_mode.setCurrentText('Source image')
    window.canvas.set_transform(ViewportTransform())
    window.cell_visible.setChecked(True)
    window.cell_opacity.setValue(100)
    window.solver_overlay.setChecked(True)
    window.solver_probability_labels.setChecked(True)

    for identity in (selection.snapshot.detection_id(2), selection.snapshot.detection_id(3),
                     selection.snapshot.detection_id(0), identities[0],
                     ResultId(identities[1].snapshot, 'cell', 1)):
        select(identity)
        canvas = paint()
        assert [text for text in canvas.labels if text.endswith('%')] == ['20%', '40%']
        assert canvas.labels.count('H') == 2
        assert window.cell_legend.text() == STATE_LEGEND
        assert 'Local mine probability' in window.solver_overlay_legend.text()
        assert 'Global mine probability' in window.solver_overlay_legend.text()

    window.cell_overlay.setCurrentText('Confidence')
    assert window.cell_legend.text() == CONFIDENCE_LEGEND
    canvas = paint()
    assert ((2.25, 1.5, 4.5, 3.25), 0xffff0000) in canvas.rects
    assert ((14.25, 1.5, 16.5, 3.25), 0xff00ff00) in canvas.rects
    assert 'H' not in canvas.labels

    window.content_mode.setCurrentText('Recognized board')
    window.canvas.set_transform(ViewportTransform())
    select(selection.snapshot.detection_id(2))
    assert window.viewer_content.board_identity == identities[1]
    assert 'Global mine probability' in window.solver_overlay_legend.text()
    assert 'Local mine probability' not in window.solver_overlay_legend.text()
    canvas = paint()
    assert canvas.labels == ['40%']
    assert ((0, 0, 32, 32), 0xff00ff00) in canvas.rects
    assert ((0, 0, 32, 32), 0xffff0000) not in canvas.rects

    window.solver_probability_labels.setChecked(False)
    canvas = paint()
    assert canvas.labels == []
    risk = ((0, 0, 32, 32), probability_color(.4))
    assert risk in canvas.rects
    window.cell_visible.setChecked(False)
    canvas = paint()
    assert risk in canvas.rects and ((0, 0, 32, 32), 0xff00ff00) not in canvas.rects
    window.solver_overlay.setChecked(False)
    window.cell_overlay.setCurrentText('Predicted states')
    window.cell_visible.setChecked(True)
    canvas = paint()
    assert 'H' in canvas.labels and risk not in canvas.rects
    assert window.cell_legend.text() == STATE_LEGEND
    assert 'off' in window.solver_overlay_legend.text()

    click(window, 3, 5)
    assert selection.geometry_id() == identities[1] and selection.selected_cell == (0, 0)
    assert controller._results == analyses
