"""Live execution retention through normal GUI-thread result publication."""
from concurrent.futures import CancelledError
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from recognition_lab.app import main_window as ui
from recognition_lab.diagnostics.live_performance import OperationReference
from recognition_lab.execution import Lifecycle
from recognition_lab.capture.frame import Frame
from recognition_lab.recognition.pipeline import CellGridError
from recognition_lab.recognition.trace import trace_scope, traced_job
from recognition_lab.recognition.state import ResultId
from recognition_lab.viewer.viewport import ViewportTransform
from tests.integration.test_capture_continuation import initialized, window
from tests.integration.test_recognition_history import prepare, recognition_executions
from tests.app.test_wheel_safe import wheel
from tests.support.cells import board, grids_result, recognition
from tests.support.observations import example, nodes
from tests.support.operations import deliver


def roots(window):
    tree = window.performance_panel.tree
    return tuple(tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount()))


def performance_visible(window):
    tabs = window.inspector_pages
    return tabs.isTabVisible(tabs.indexOf(window.performance_panel.inspector))


def test_recognition_inspector_tab_preference_survives_selection_and_temporary_fallback(app, window, monkeypatch):
    initialized(window)
    tabs, state = window.inspector_pages, window.session.selection
    performance = window.performance_panel.inspector
    properties = window._inspector_widgets['properties']
    image = window.inspector_controller.image_inspector
    # Reuse the existing traced run fixture to publish associations for both grids.
    traced_fixture(window, monkeypatch)
    run(app, window, 'all')
    state = window.session.selection
    first = state.snapshot.geometry_id(0)
    second = state.snapshot.geometry_id(1)
    state.select(first)
    window.refresh_selection()
    assert performance_visible(window)
    window.show()
    window.inspection_tabs.setCurrentWidget(window.inspector_panel)
    app.processEvents()

    bar = tabs.tabBar()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(tabs.indexOf(performance)).center())
    assert tabs.currentWidget() is performance
    state.select(second)
    window.refresh_selection()
    assert tabs.currentWidget() is performance

    # Image remains available without a selected result, so the preference falls back.
    state.select(None)
    window.refresh_selection()
    assert tabs.currentWidget() is image
    state.select(first)
    window.refresh_selection()
    assert tabs.currentWidget() is performance

    # A manual choice replaces the preference for subsequent selections.
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(tabs.indexOf(properties)).center())
    state.select(second)
    window.refresh_selection()
    assert tabs.currentWidget() is properties

    # Explicit inspection navigation and the Performance Explorer do not change it.
    window.select_inspector_page('performance')
    window.select_inspector_page('image')
    assert tabs.currentWidget() is image
    window.select_inspector_page('properties')
    state.select(first)
    window.refresh_selection()
    assert tabs.currentWidget() is properties
    window.explorer_tabs.setCurrentWidget(window.performance_panel.explorer)
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    state.select(second)
    window.refresh_selection()
    assert tabs.currentWidget() is properties
    window.explorer_tabs.setCurrentWidget(window.performance_panel.explorer)
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    state.select(first)
    window.refresh_selection()
    assert tabs.currentWidget() is properties
    window.history_inspector.navigate.emit('history-test-record')
    assert tabs.currentWidget() is properties

    # Remember Performance, then replace the image and prove that preference returns.
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton,
                     pos=bar.tabRect(tabs.indexOf(performance)).center())
    assert tabs.currentWidget() is performance
    window.set_frame(Frame(np.array(Image.new('RGB', (32, 20), 'white')), None, 'replacement'))
    assert tabs.currentWidget() is image
    result = grids_result(board(), board(offset=12))
    window.recognition_controller.accept_result(result)
    run(app, window, 'all')
    state = window.session.selection
    state.select(state.snapshot.geometry_id(0))
    window.refresh_selection()
    assert performance_visible(window)
    assert tabs.currentWidget() is performance


def measurement(window, name):
    properties = window.performance_panel.inspector.properties
    return next((item.text(1) for index in range(properties.topLevelItemCount())
                 if (item := properties.topLevelItem(index)).text(0) == name), None)


def run(app, window, mode):
    window.recognition_controller.run(mode)
    deliver(app, window.operations)


def viewer_point(window, x, y):
    x, y = window.canvas.transform.to_viewport(x, y)
    point = QPoint(round(x), round(y))
    assert window.canvas.rect().contains(point)
    return point


def click_viewer(window, x, y, *, modifiers=Qt.KeyboardModifier.NoModifier):
    QTest.mouseClick(window.canvas, Qt.MouseButton.LeftButton, modifiers, viewer_point(window, x, y))


def click_annotation(window, identity):
    canvas = window.canvas
    canvas.repaint()
    hit, = [hit for hit in canvas._painted_annotations if hit.identity == identity and hit.cell is None]
    left, top, right, bottom = hit.bounds
    point = viewer_point(window, (left + right) / 2, (top + bottom) / 2)
    assert canvas.annotation_at(window.session.selection.snapshot, (point.x(), point.y())) == hit
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=point)


def traced_fixture(window, monkeypatch, *, valid_cells=False):
    predictions = board(), board(offset=12)
    if valid_cells:
        for prediction in predictions:
            prediction.extraction_valid[:] = True
    geometry = grids_result(*predictions)
    detected = replace(geometry, grids=[], geometry_provenance=None)
    pipeline = window.pipeline
    pipeline.phase, pipeline.phase_id = object(), 2
    pipeline.cell, pipeline.cell_id = SimpleNamespace(spec=SimpleNamespace(architecture='fixture')), 3
    pipeline.numeric = pipeline.numeric_id = None

    @traced_job('Detection API', lambda value, trace: replace(value, execution_trace=trace, detection_trace=trace))
    def detect(image, settings):
        return replace(detected, detections=[replace(d) for d in detected.detections], timings={})

    @traced_job('Geometry API', lambda value, trace: replace(value, execution_trace=trace))
    def locate(image, result, settings):
        return replace(geometry, detections=result.detections, detection_provenance=result.detection_provenance,
                       grids=[replace(g, timings={'total grid geometry ms': 10. + g.detection_index})
                              for g in geometry.grids], timings={})

    @traced_job('Cell recognition API', lambda value, trace: replace(value, execution_trace=trace))
    def cells(image, result, grid):
        with trace_scope('Forward'):
            return recognition(image, result, grid, predictions[grid.detection_index])

    monkeypatch.setattr(pipeline, 'detect', detect)
    monkeypatch.setattr(pipeline, 'geometry', locate)
    monkeypatch.setattr(pipeline, 'recognize_cells', cells)
    return cells


def test_replacements_keep_complete_runs_and_history(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch, valid_cells=True)
    store = recorder.repository.store
    image = window.session.frame.image
    acquisition = window.live_performance.operation_for(image)
    first_root = window.performance_panel._roots[0]
    run(app, window, 'all')
    state = window.session.selection
    execution, = recognition_executions(store, context)
    _, original_trace = window.performance_panel._traces
    first, second = (value for _, value in state.cell_results())
    live = window.live_performance
    ref = live.operation_for(second)
    assert ref.execution_id == execution.id and ref != live.operation_for(first)
    assert original_trace.spans[ref.span_id].name == 'Grid (detection 2)'
    assert roots(window) == ('Open Image · E0001', 'Run All · E0002')

    state.select(state.snapshot.geometry_id(1))
    for number in (3, 4):
        window.recognition_controller.run_cells()
        deliver(app, window.operations)
        assert roots(window) == ('Open Image · E0001', 'Run All · E0002', f'Cell recognition · E{number:04d}')
        assert live.operation_for(second) is None and live.operation_for(first).execution_id == execution.id
        assert window.performance_panel._traces[1] == original_trace
        root = window.performance_panel._roots[1]
        def span_ids(node):
            return [node.span_id, *(span for child in node.children for span in span_ids(child))]
        assert set(span_ids(root)) == {span.id for span in original_trace.spans}

    run(app, window, 'geometry')
    assert roots(window) == ('Open Image · E0001', 'Run All · E0002', 'Geometry · E0005')
    assert live.operation_for(state.detection_identity).execution_id == execution.id
    assert live.operation_for(state.geometry_identity).execution_id == recognition_executions(store, context)[3].id
    state.select(state.snapshot.geometry_id(1))
    window.refresh_selection()
    assert performance_visible(window)
    assert measurement(window, 'Execution ID') == 'E0005'
    assert measurement(window, 'Wall time') == '11.000 ms'

    run(app, window, 'all')
    assert roots(window) == ('Open Image · E0001', 'Run All · E0006')
    state.select(state.snapshot.geometry_id(0))
    assert not window.solver_controller.prerequisites()
    window.solver_controller.run()
    deliver(app, window.operations)
    solver_execution = store.children(context.id)[-1]
    assert roots(window) == ('Open Image · E0001', 'Run All · E0006',
                             f'Solver analysis · {solver_execution.readable_id}')
    panel = window.performance_panel
    jobs = window.diagnostics_panel.timeline.jobs
    for root in panel._roots:
        record = store.get(root.execution_id)
        assert root.session_execution_id == record.readable_id
        assert record.readable_id in jobs.itemText(jobs.findData(root.trace_id)).split(' · ')
    assert live.operation_for(image) == acquisition and window.performance_panel._roots[0] == first_root
    run(app, window, 'yolo')
    assert roots(window) == ('Open Image · E0001', 'Detection · E0008')
    history = store.children(context.id)
    assert len(history) == 8
    assert all(item.status == Lifecycle.COMPLETED for item in history)
    trace_ref, = [ref for ref in store.output_artifacts(execution.id) if ref.artifact_type == 'recognition_trace']
    assert recorder.repository.payload(trace_ref.id) == original_trace

    path = tmp_path / 'next.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    assert roots(window) == ('Open Image · E0009',) and len(window.performance_panel._traces) == 1
    assert live.operation_for(image) is None
    run(app, window, 'yolo')
    assert roots(window) == ('Open Image · E0009', 'Detection · E0010')
    assert store.children(context.id) == history


@pytest.mark.parametrize('attempt', ['bad_file', 'screen_failure', 'region_cancelled'])
def test_unsuccessful_acquisition_preserves_current_producers(app, window, tmp_path, monkeypatch, attempt):
    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    run(app, window, 'all')
    frame, generation, result = window.session.frame, window.session.generation, window.session.result
    state, live = window.session.selection, window.live_performance
    panel = window.performance_panel
    previous_roots, previous_traces = panel._roots, panel._traces
    assert roots(window) == ('Open Image · E0001', 'Run All · E0002')
    owners = (frame.image, state.detection_identity, state.geometry_identity,
              *(value for _, value in state.cell_results()))
    references = tuple(live.operation_for(owner) for owner in owners)
    assert all(reference is not None for reference in references)
    panel.select_trace_span(previous_traces[0].id, previous_traces[0].root.id)
    operation = panel.selected_key
    timeline = window.diagnostics_panel.timeline
    selected_span = timeline.selected_identity
    store = recorder.repository.store
    contexts = store.children(recorder.repository.session.id)
    history = store.children(context.id)
    operations = tuple(store.children(execution.id) for execution in history)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))

    def fail_capture(*args):
        raise RuntimeError('capture backend failed')

    monkeypatch.setattr(ui, 'capture_frame', fail_capture)
    if attempt == 'bad_file':
        window.load_image(tmp_path / 'missing.png')
    else:
        monkeypatch.setattr(ui, 'select_region', lambda *args: None)
        window.capture(attempt == 'region_cancelled')

    assert len(warnings) == int(attempt != 'region_cancelled')
    assert not window.capture_in_progress
    assert window.session.frame is frame and window.session.generation == generation
    assert window.session.result is result
    window.refresh_performance()
    assert panel._roots == previous_roots and panel._traces == previous_traces
    assert panel.selected_key == operation and timeline.selected_identity == selected_span
    assert tuple(live.operation_for(owner) for owner in owners) == references
    assert recorder.current_context == context and recorder.acquisition_execution_id == history[0].id
    assert store.children(recorder.repository.session.id) == contexts
    assert store.children(context.id) == history
    assert tuple(store.children(execution.id) for execution in history) == operations
    run(app, window, 'all')
    assert roots(window) == ('Open Image · E0001', 'Run All · E0003')


def test_recognition_group_and_cell_performance_keep_viewer_context(app, window, tmp_path, monkeypatch):
    prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    original_detect = window.pipeline.detect

    def detect(*args):
        from recognition_lab.recognition.results import Detection

        value = original_detect(*args)
        return replace(value, detections=[*value.detections, Detection('game_region', .9, (0, 0, 30, 11))])

    monkeypatch.setattr(window.pipeline, 'detect', detect)
    run(app, window, 'all')
    panel, tabs = window.performance_panel, window.inspector_pages
    state = window.session.selection
    window.result_tree.setCurrentItem(window.result_tree.topLevelItem(0))
    assert window.result_tree_controller.current_identity().kind == 'game'
    assert state.selected is None and performance_visible(window)
    assert tabs.currentWidget() is window._inspector_widgets['properties']
    window.select_inspector_page('image')
    window.refresh_performance()
    assert tabs.currentWidget() is window.inspector_controller.image_inspector

    window.canvas.set_transform(ViewportTransform(2, 13, 17))
    visual = window.visualization_state
    timeline = window.diagnostics_panel.timeline
    before = (window.canvas.transform, visual.scope, visual.context, window.layers(),
              panel.selected_key, timeline.selected_identity, window.diagnostics_panel.performance.toPlainText())
    window.select_inspector_page('performance')
    assert tabs.currentWidget() is panel.inspector
    operations = panel.inspector.operations
    assert not operations.isHidden() and operations.count() == 5
    assert operations.itemText(0) == 'Detection'
    assert not wheel(operations, -120).isAccepted() and operations.currentIndex() == 0
    assert measurement(window, 'Execution ID') == 'E0002'
    assert 'Shared screenshot-level detection' in measurement(window, 'Scope')
    operations.setCurrentIndex(operations.findText('Grid 2 (detection 2)'))
    assert measurement(window, 'Wall time') == '11.000 ms'
    window.refresh_performance()
    assert tabs.currentWidget() is panel.inspector
    assert operations.currentText() == 'Grid 2 (detection 2)'
    assert window.explorer_tabs.currentWidget() is window.recognition_explorer
    assert state.selected is None and window.result_tree.currentItem() is window.result_tree.topLevelItem(0)
    assert before == (window.canvas.transform, visual.scope, visual.context, window.layers(),
                      panel.selected_key, timeline.selected_identity, window.diagnostics_panel.performance.toPlainText())

    # The out-of-region timer has only the screenshot-wide detector measurement.
    window.result_tree.setCurrentItem(window.result_tree.topLevelItem(1))
    assert window.result_tree_controller.current_identity().kind == 'unassociated'
    assert performance_visible(window) and operations.isHidden() and operations.count() == 1

    state.select(ResultId(state.snapshot.geometry_id(1).snapshot, 'cell', 1))
    window.refresh_selection()
    assert performance_visible(window)
    assert 'one grid' in measurement(window, 'Scope')
    assert state.select_cell(0, 1)
    window.refresh_selection()
    assert tabs.currentWidget() is window.inspector_controller.cell_inspector
    window.select_inspector_page('performance')
    assert 'Shared grid-level cell recognition' in measurement(window, 'Scope')
    assert measurement(window, 'Grid 2 — cells') == '25.000 ms'
    assert measurement(window, 'Execution ID') == 'E0002'
    window.explorer_tabs.setCurrentWidget(panel.explorer)
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    assert tabs.currentWidget() is panel.inspector
    assert state.selected_cell == (0, 1)
    assert 'Shared grid-level cell recognition' in measurement(window, 'Scope')


def test_viewer_targets_keep_their_inspector_context_across_outer_tabs(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    run(app, window, 'all')
    state, panel = window.session.selection, window.performance_panel
    timeline = window.diagnostics_panel.timeline
    tabs = window.inspector_pages
    window.resize(1250, 840)
    window.show()
    app.processEvents()
    window.layer_widgets['boundaries'].setChecked(True)
    window.layer_widgets['detection_labels'].setChecked(False)
    transform = ViewportTransform(12, 20, 25)
    window.canvas.set_transform(transform)
    layers = window.layers()

    # Toolbars can move the canvas while its image stays anchored to the window.
    def window_transform():
        canvas = window.canvas
        return canvas.transform.panned(*canvas.window_origin())

    live_transform = window_transform()
    live_image, live_size = window.canvas.source_image, window.canvas.image_size

    def assert_producer(owner):
        reference = window.live_performance.operation_for(owner)
        trace = next(root.trace_id for root in panel._roots if root.execution_id == reference.execution_id)
        assert panel.selected_key == panel._trace_keys[trace, reference.span_id]
        assert timeline.selected_identity == (trace, reference.span_id)
        assert window.explorer_tabs.currentWidget() is panel.explorer
        assert window.inspection_tabs.currentWidget() is window.layers_panel
        app.processEvents()
        assert window.canvas.source_image is live_image
        assert window.canvas.image_size == live_size
        assert window.canvas.mode == 'manual'
        assert window_transform() == live_transform
        assert window.layers() == layers

    def visible_pages():
        return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]

    window.inspection_tabs.setCurrentWidget(window.layers_panel)
    click_viewer(window, 5, 15)
    assert state.selected == state.snapshot.detection_id(2)
    assert tabs.currentWidget() is window.inspector_controller.inspect.parentWidget()
    click_viewer(window, 30, 18)
    assert state.selected is None and tabs.currentWidget() is window.inspector_controller.image_inspector
    click_viewer(window, 6, 5)
    assert state.selected_cell == (1, 1) and tabs.currentWidget() is window.inspector_controller.cell_inspector
    assert window.explorer_tabs.currentWidget() is window.recognition_explorer
    assert window.inspection_tabs.currentWidget() is window.layers_panel
    cell_pages = visible_pages()
    assert cell_pages == ['Properties', 'Cell', 'Performance', 'Image']

    window.explorer_tabs.setCurrentWidget(panel.explorer)
    assert visible_pages() == cell_pages
    assert tabs.currentWidget() is window.inspector_controller.cell_inspector
    panel.tree.collapseAll()
    click_viewer(window, 5, 15)
    assert state.selected == state.snapshot.detection_id(2) and state.selected_cell is None
    assert_producer(state.detection_identity)
    assert panel.tree.currentItem().parent().isExpanded()

    click_viewer(window, 30, 18)
    click_annotation(window, state.snapshot.geometry_id(0))
    assert state.selected == state.snapshot.geometry_id(0)
    assert_producer(state.geometry_identity)

    click_viewer(window, 6, 5)
    assert state.selected.kind == 'cell' and state.selected_cell == (1, 1)
    assert_producer(state.cell_result)
    assert visible_pages() == cell_pages
    assert tabs.currentWidget() is window.inspector_controller.cell_inspector
    operation = panel.tree.currentItem()
    panel.tree.itemClicked.emit(operation, 0)
    assert visible_pages() == ['Performance', 'Image']
    assert tabs.currentWidget() is panel.inspector
    assert panel.inspector.title.text() == operation.text(0)
    assert window.inspection_tabs.currentWidget() is window.layers_panel
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    assert visible_pages() == ['Performance', 'Image']
    window.explorer_tabs.setCurrentWidget(panel.explorer)
    window.actions['select_cells'].setChecked(True)
    click_viewer(window, 3, 2, modifiers=Qt.KeyboardModifier.ShiftModifier)
    assert state.selected_cell == (0, 0) and state.refresh_cells == ((0, 0),)
    assert visible_pages() == cell_pages
    assert tabs.currentWidget() is window.inspector_controller.cell_inspector
    assert_producer(state.cell_result)
    window.actions['select_cells'].setChecked(False)

    transform = ViewportTransform(12, 20, 25)
    window.canvas.set_transform(transform)

    item, span = panel.tree.currentItem(), timeline.selected_identity
    tabs.setCurrentWidget(window.inspector_controller.image_inspector)
    click_viewer(window, 30, 18)
    assert state.selected is None and state.selected_cell is None
    assert panel.tree.currentItem() is item and timeline.selected_identity == span
    assert tabs.currentWidget() is window.inspector_controller.image_inspector

    # The current geometry remains selectable even if its explicit reference cannot be resolved.
    for invalid in (None, OperationReference('missing', 1)):
        with monkeypatch.context() as missing:
            missing.setattr(window.live_performance, 'operation_for', lambda owner: invalid)
            click_annotation(window, state.snapshot.geometry_id(0))
    assert state.selected == state.snapshot.geometry_id(0)
    assert panel.tree.currentItem() is item and timeline.selected_identity == span
    assert tabs.currentWidget() is window._inspector_widgets['properties']
    assert window.explorer_tabs.currentWidget() is panel.explorer
    assert window.inspection_tabs.currentWidget() is window.layers_panel

    app.processEvents()
    live_transform = window_transform()
    live_key = panel.selected_key
    execution, = recognition_executions(recorder.repository.store, context)
    window.history_panel.select_record(execution.id)
    window.canvas.set_transform(ViewportTransform(10, 18, 22))
    click_viewer(window, 5, 15)
    assert state.selected == state.snapshot.geometry_id(0)
    assert panel.historical and panel.selected_key is not None
    historical_item, historical_span = panel.tree.currentItem(), timeline.selected_identity
    assert tabs.currentWidget() is window.history_inspector
    assert visible_pages() == ['Performance', 'History']
    assert window.inspection_tabs.currentWidget() is window.layers_panel
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    window.result_tree.setCurrentItem(window.result_tree.topLevelItem(0))
    window.explorer_tabs.setCurrentWidget(panel.explorer)
    assert state.selected == state.snapshot.geometry_id(0)
    assert panel.tree.currentItem() is historical_item and timeline.selected_identity == historical_span
    assert visible_pages() == ['Performance', 'History']
    panel.tree.itemClicked.emit(historical_item, 0)
    assert tabs.currentWidget() is panel.inspector
    assert window.history_viewer.record == execution
    window.history_panel.return_to_live()
    assert tabs.currentWidget() is window._inspector_widgets['properties']
    assert window.inspection_tabs.currentWidget() is window.layers_panel
    assert window.explorer_tabs.currentWidget() is panel.explorer
    app.processEvents()
    assert not panel.historical and panel.selected_key == live_key
    assert timeline.selected_identity == span
    assert window.canvas.mode == 'manual'
    assert window_transform() == live_transform


def test_trials_and_observations_require_current_explicit_measurements(window, monkeypatch):
    result, _, _ = example()
    result.grids[0].timings.update({'total grid geometry ms': 30., 'preliminary search ms': 8.,
                                   'final inference and search ms': 12.})
    window.recognition_controller.accept_result(result)
    state, live = window.session.selection, window.live_performance
    groups = nodes(state.snapshot)
    trial = groups['preliminary'].children[1].id
    observation = groups['observations'].children[2].id
    state.select(trial)
    window.refresh_selection()
    assert not performance_visible(window)

    live.started(1, 'geometry recognition', window.session.generation, 'geometry-original')
    window.record_recognition_result(1, 'geometry', result)
    window.refresh_selection()
    assert performance_visible(window)
    assert measurement(window, 'Execution ID') == 'Unavailable'
    assert measurement(window, 'Wall time') == 'Unavailable'
    assert measurement(window, 'Compact predictor') == '1.000 ms'
    assert measurement(window, 'Local lattice fitting') == '2.000 ms'

    # An unpredicted observation still belongs to the measured search phase.
    state.select(observation)
    window.refresh_selection()
    assert performance_visible(window)
    assert 'Shared final inference and boundary search' in measurement(window, 'Scope')
    assert measurement(window, 'Wall time') == '12.000 ms'
    window.select_inspector_page('performance')

    for invalid in (OperationReference('geometry-original', 99), OperationReference('pruned', None)):
        with monkeypatch.context() as stale:
            stale.setattr(live, 'operation_for', lambda owner: invalid)
            window.refresh_inspector_tabs()
            assert not performance_visible(window)
            assert window.inspector_pages.currentWidget() is window._inspector_widgets['properties']

    replacement = replace(result, grids=[replace(result.grids[0], timings={})])
    window.recognition_controller.accept_result(replacement, geometry_update=True)
    live.started(2, 'geometry recognition', window.session.generation, 'geometry-replacement')
    window.record_recognition_result(2, 'geometry', replacement)
    assert not state.select(observation)
    state.select(nodes(state.snapshot)['observations'].children[2].id)
    window.refresh_selection()
    assert not performance_visible(window)
    assert live.operation_for(state.geometry_identity).execution_id == 'geometry-replacement'


def test_partial_failed_and_cancelled_attempts(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    original_cells = traced_fixture(window, monkeypatch)
    original_detect = window.pipeline.detect
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)

    def cells(image, result, grid):
        if grid.detection_index == 1:
            raise CellGridError('failed cell')
        return original_cells(image, result, grid)

    monkeypatch.setattr(window.pipeline, 'recognize_cells', cells)
    run(app, window, 'all')
    assert roots(window) == ('Open Image · E0001', 'Run All · E0002 [partial]')
    assert len(window.session.selection.cell_results()) == 1
    assert any(span.status == 'failed' for span in window.performance_panel._traces[1].spans)

    for error, status in ((RuntimeError, 'failed'), (CancelledError, 'cancelled')):
        @traced_job('Detection API', lambda value, trace: value)
        def detect(*args):
            with trace_scope('Detector operation'):
                raise error('fixture')
        monkeypatch.setattr(window.pipeline, 'detect', detect)
        run(app, window, 'yolo')
        record = recorder.repository.store.children(context.id)[-1]
        assert roots(window)[-1] == f'Detection · {record.readable_id} [{status}]'
        assert window.performance_panel._roots[-1].execution_id == record.id
        assert [span.name for span in window.performance_panel._traces[-1].spans] == [
            'Detection API', 'Detector operation']

    monkeypatch.setattr(window.pipeline, 'detect', original_detect)
    run(app, window, 'yolo')
    assert roots(window) == ('Open Image · E0001', 'Detection · E0005')
    store = recorder.repository.store
    executions = recognition_executions(store, context)
    assert [item.status for item in executions] == [
        Lifecycle.COMPLETED, Lifecycle.FAILED, Lifecycle.CANCELLED, Lifecycle.COMPLETED]
    for execution in executions[1:3]:
        trace_ref, = [ref for ref in store.output_artifacts(execution.id) if ref.artifact_type == 'recognition_trace']
        assert len(recorder.repository.payload(trace_ref.id).spans) == 2


def test_numeric_replacement_preserves_other_producers_and_run_all_history(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.results import Detection
    from tests.recognition.test_numeric_pipeline import Model

    recorder, context = prepare(window, tmp_path)
    traced_fixture(window, monkeypatch)
    pipeline = window.pipeline
    pipeline.numeric = SimpleNamespace(model=Model(), metadata={})
    pipeline.numeric_id, pipeline.numeric_path = 4, 'numeric.pt'
    pipeline.numeric_identity = SimpleNamespace(sha256='fixture', fingerprint_status='available')
    original_detect = pipeline.detect

    def detect(*args):
        detected = original_detect(*args)
        return replace(detected, detections=[*detected.detections,
            Detection('mine_counter', .9, (1, 12, 7, 16)),
            Detection('mine_counter', .9, (18, 12, 24, 16))])

    monkeypatch.setattr(pipeline, 'detect', detect)
    run(app, window, 'all')
    state, live = window.session.selection, window.live_performance
    repo = recorder.repository
    store = repo.store
    original_record, = recognition_executions(store, context)
    original_operations = store.children(original_record.id)
    original_artifacts = store.execution_output_artifacts(original_record.id)
    _, original_root = window.performance_panel._roots
    acquisition_trace, original_trace = window.performance_panel._traces
    original_values = dict(state.numeric_results)
    assert [value.detection.name for value in original_values.values()] == ['timer', 'mine_counter', 'mine_counter']
    selected_index = 3

    def current(index):
        return state.current_numeric_result(index, window.session.frame.image, pipeline)

    def resolve(reference, trace):
        span, = [span for span in trace.spans if span.id == reference.span_id]
        assert (trace.id, span.id) in window.performance_panel._trace_keys
        return span

    original_refs = {index: live.operation_for(value) for index, value in original_values.items()}
    assert len(set(original_refs.values())) == len(original_values)
    for index, value in original_values.items():
        ref = original_refs[index]
        assert ref.execution_id == original_record.id
        producer = resolve(ref, original_trace)
        assert producer.name == f'{value.detection.name} (detection {index + 1})'
        assert original_trace.spans[producer.parent_id].name == 'Numeric recognition stage'
        assert any(span.parent_id == producer.id and span.name == 'Numeric recognition API'
                   for span in original_trace.spans)

    state.select(state.snapshot.detection_id(selected_index))
    window.refresh_selection()
    window.select_inspector_page('performance')
    panel = window.performance_panel
    operations = panel.inspector.operations
    assert operations.count() == 2
    operations.setCurrentIndex(1)
    assert measurement(window, 'Execution ID') == 'E0002'
    old_duration = measurement(window, 'Wall time')
    previous = original_values[selected_index]
    for number in (3, 4):
        window.recognition_controller.run_numeric()
        deliver(app, window.operations)
        assert roots(window) == ('Open Image · E0001', 'Run All · E0002', f'Numeric recognition · E{number:04d}')
        value = current(selected_index)
        assert value is not None and value is not previous
        assert live.operation_for(previous) is None
        ref = live.operation_for(value)
        assert ref.execution_id == recognition_executions(store, context)[number - 2].id
        trace = value.execution_trace
        assert resolve(ref, trace) == trace.root
        assert trace.root.name == 'Numeric recognition API'
        assert any(span.parent_id == ref.span_id and span.name == 'Numeric crop extraction'
                   for span in trace.spans)
        for index in original_values.keys() - {selected_index}:
            assert current(index) is original_values[index]
            assert live.operation_for(current(index)) == original_refs[index]
            resolve(original_refs[index], original_trace)
        assert window.performance_panel._roots[1] == original_root
        assert window.performance_panel._traces == (acquisition_trace, original_trace, trace)
        assert window.inspector_pages.currentWidget() is panel.inspector
        assert operations.currentIndex() == 1
        assert measurement(window, 'Execution ID') == store.get(ref.execution_id).readable_id
        previous = value

    panel.select_trace_span(original_trace.id, original_refs[selected_index].span_id)
    assert window.explorer_tabs.currentWidget() is window.recognition_explorer
    assert operations.isHidden()
    assert measurement(window, 'Execution ID') == 'E0002'
    assert measurement(window, 'Wall time') == old_duration
    window.explorer_tabs.setCurrentWidget(panel.explorer)
    assert window.inspector_pages.currentWidget() is panel.inspector
    assert measurement(window, 'Execution ID') == 'E0002'
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)

    state.select(ResultId(state.selected.snapshot, 'numeric', selected_index))
    window.inspect_recognition_selection()
    assert performance_visible(window) and operations.isHidden()
    assert window.inspector_pages.currentWidget() is window.inspector_controller.numeric_diagnostics
    window.select_inspector_page('performance')
    window.history_panel.select_record(original_record.id)
    assert performance_visible(window)
    assert window.inspector_pages.currentWidget() is window.history_inspector
    assert current(selected_index) is previous
    window.history_panel.return_to_live()
    assert window.inspector_pages.currentWidget() is panel.inspector
    assert measurement(window, 'Execution ID') == 'E0004'

    window.resize(1250, 840)
    window.show()
    app.processEvents()
    window.layer_widgets['numeric'].setChecked(True)
    window.layer_widgets['detection_labels'].setChecked(False)
    window.canvas.set_transform(ViewportTransform(12, 20, 25))
    numeric = ResultId(state.snapshot.detection_id(selected_index).snapshot, 'numeric', selected_index)
    click_viewer(window, 30, 18)
    click_annotation(window, numeric)
    assert state.selected == numeric and window.explorer_tabs.currentWidget() is window.recognition_explorer
    assert window.inspector_pages.currentWidget() is window.inspector_controller.numeric_diagnostics

    panel.select_trace_span(original_trace.id, original_refs[selected_index].span_id)
    window.inspection_tabs.setCurrentWidget(window.solver_panel)
    window.explorer_tabs.setCurrentWidget(panel.explorer)
    click_annotation(window, numeric)
    timeline = window.diagnostics_panel.timeline
    assert timeline.selected_identity == (previous.execution_trace.id, live.operation_for(previous).span_id)
    assert panel.selected_key == panel._trace_keys[timeline.selected_identity]
    assert window.inspector_pages.currentWidget() is window.inspector_controller.numeric_diagnostics
    assert measurement(window, 'Execution ID') == 'E0004'
    assert window.explorer_tabs.currentWidget() is panel.explorer
    assert window.inspection_tabs.currentWidget() is window.solver_panel

    window.layer_widgets['numeric'].setChecked(False)
    click_viewer(window, 4, 14)
    assert state.selected == state.snapshot.detection_id(selected_index)
    detector = live.operation_for(state.detection_identity)
    assert timeline.selected_identity == (original_trace.id, detector.span_id)
    assert measurement(window, 'Execution ID') == 'E0002'

    run(app, window, 'all')
    assert roots(window) == ('Open Image · E0001', 'Run All · E0005')
    assert live.operation_for(previous) is None
    assert all(live.operation_for(value) is None for value in original_values.values())
    assert len(recognition_executions(store, context)) == 4
    assert store.get(original_record.id) == original_record
    assert store.children(original_record.id) == original_operations
    assert store.execution_output_artifacts(original_record.id) == original_artifacts
    trace_ref, = [ref for ref in original_artifacts if ref.artifact_type == 'recognition_trace']
    assert repo.payload(trace_ref.id) == original_trace
