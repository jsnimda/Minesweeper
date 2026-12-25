from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.labels import VISIBLE_CLASSES
from recognition_lab.app.operations import Operation
from recognition_lab.capture.frame import Frame
from recognition_lab.solver_controller import SolverController, SolverSettings
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition
from tests.support.recognition import recognition_controller, recognition_session


@pytest.fixture
def setup(request):
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    pipeline = cell_pipeline()
    predictions = [board(), board(offset=10)]
    for value in predictions:
        value.extraction_valid[:] = True
        value.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
        value.visible_predictions[0, 0] = VISIBLE_CLASSES.index('one')
    from recognition_lab.recognition.results import Detection
    result = grids_result(*predictions)
    result.detections.extend([
        Detection('game_region', .9, (0, 0, 10, 20)),
        Detection('game_region', .9, (10, 0, 20, 20)),
        Detection('mine_counter', .9, (11, 10, 19, 12)),
        Detection('mine_counter', .9, (1, 10, 9, 12)),
    ])
    session = recognition_session(image)
    if getattr(request, 'param', None) == 'refresh':
        from tests.integration.test_geometry_recapture import frame
        session.replace_frame(replace(frame(), image=image))
    if getattr(request, 'param', None) == 'mapped':
        from recognition_lab.recognition.results import DetectionResult
        result.reuse_detection(DetectionResult((Detection('timer', .9, (25, 0, 30, 5)), *result.detections),
                                               result.detection_provenance, session.frame), range(1, 8))
    if getattr(request, 'param', None) == 'ambiguous':
        result.detections.append(Detection('mine_counter', .9, (1, 13, 9, 15)))
    pipeline.numeric, pipeline.numeric_id = object(), 4
    session.selection.replace(result)
    selection = session.selection
    pending, warnings, logs, changes = [], [], [], []
    operations = SimpleNamespace(active=False, current_job=7,
        start_worker=lambda fn, done, **kwargs: pending.append((fn, done, kwargs)))
    recognition_controller(session, pipeline, operations)
    values = [publish(selection, recognition(image, result, grid, value))
              for grid, value in zip(result.grids, predictions)]
    selection.select(selection.snapshot.geometry_id(0))
    settings = [SolverSettings(mode='deduction', node_budget=100)]
    controller = SolverController(session, operations, settings=lambda: settings[0],
                                  capture_in_progress=lambda: False,
                                  changed=lambda: changes.append(True),
                                  warn=lambda *args: warnings.append(args),
                                  log_event=lambda *args: logs.append(args))
    return SimpleNamespace(session=session, selection=selection, controller=controller,
                           settings=settings, pending=pending, values=values, pipeline=pipeline,
                           logs=logs, warnings=warnings, changes=changes, image=image, result=result)


def counter(setup, text, index=6):
    from tests.support.numeric import numeric_value
    value = numeric_value(setup.image, setup.result, index, text)
    value.publish(setup.session.frame)
    setup.selection.set_numeric_result(index, value)
    return value.evidence


def complete(setup):
    worker, done, options = setup.pending.pop()
    assert options['operation'] == 'solver analysis'
    value = worker()
    done(value)
    return value


def test_dispatch_execution_and_per_grid_results(setup):
    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    setup.controller.run()
    assert setup.controller.current_result is None and 'Analyzing' in setup.controller.status
    setup.selection.select(b)
    value = complete(setup)
    assert setup.controller.current_result is None
    assert setup.controller.result_for(a) is value
    setup.controller.run()
    second = complete(setup)
    assert setup.controller.current_result is second
    assert setup.controller.result_for(a) is value
    assert 'safe' in setup.controller.status and 'unresolved' in setup.controller.status
    assert 'Method:' in setup.controller.status and 'ms' in setup.controller.status
    assert 'proven consistent' in setup.controller.status


def test_settings_invalidation_and_stale_completion(setup):
    setup.controller.run()
    worker, done, _ = setup.pending.pop()
    value = worker()
    setup.settings[0] = SolverSettings(mode='probability', use_global_mine_count=False, node_budget=7)
    setup.controller.settings_changed()
    done(value)
    assert setup.controller.current_result is None and 'Obsolete' in setup.logs[-1][2]
    setup.controller.run()
    result = complete(setup)
    assert result.request.settings == setup.settings[0]
    assert result.analysis.mode == 'probability'
    setup.controller.settings_changed()
    assert setup.controller.current_result is None


@pytest.mark.parametrize('change', ['frame', 'geometry', 'recognition', 'clear_restore', 'model'])
def test_stale_result_and_prior_result_are_invalidated(setup, change):
    setup.controller.run(); old = complete(setup)
    setup.controller.run(); worker, done, _ = setup.pending.pop(); value = worker()
    state = setup.selection
    identity = state.geometry_id()
    if change == 'frame':
        setup.session.replace_frame(Frame(setup.image.copy(), None, 'new'))
    elif change == 'geometry':
        state.replace(setup.result, geometry_update=True)
    elif change == 'recognition':
        publish(state, replace(setup.values[0], duration_ms=99.0))
    elif change == 'clear_restore':
        state.clear_cell_result(identity)
        publish(state, setup.values[0])
    else:
        setup.pipeline.cell_id = 500
    done(value)
    assert setup.controller.current_result is None
    assert setup.controller.result_for(identity) is None
    assert 'Obsolete' in setup.logs[-1][2]
    assert old is not value


def publish_changed_cell(setup, *, valid=True, state='revealed_empty'):
    previous = setup.values[0]
    value = SimpleNamespace(**vars(previous.board))
    value.extraction_valid = value.extraction_valid.copy()
    value.visible_predictions = value.visible_predictions.copy()
    value.extraction_valid[0, 0] = valid
    value.visible_predictions[0, 0] = VISIBLE_CLASSES.index(state)
    publish(setup.selection, replace(previous, board=value))


def test_invalid_extraction_blocks_dispatch_and_unsupported_class_errors(setup):
    publish_changed_cell(setup, valid=False)
    setup.controller.run()
    assert not setup.pending and 'valid extraction' in setup.warnings[-1][1]
    publish_changed_cell(setup, state='mine')
    setup.controller.run()
    worker, _, _ = setup.pending.pop()
    with pytest.raises(ValueError, match='terminal-game class') as exc:
        worker()
    operation = Operation(7, 'solver analysis', True, lambda _: None)
    assert setup.controller.handle_failure(operation, str(exc.value), 'details')
    assert setup.warnings[-1][0] == 'Solver analysis failed'
    assert setup.controller.current_result is None


def test_stale_failure_is_suppressed(setup):
    setup.controller.run()
    setup.controller.settings_changed()
    operation = Operation(7, 'solver analysis', True, lambda _: None)
    assert setup.controller.handle_failure(operation, 'error', 'details')
    assert not setup.warnings and 'Obsolete' in setup.logs[-1][2]


def test_status_distinguishes_unknown_and_contradictory(setup):
    counter(setup, '1')
    setup.settings[0] = SolverSettings(mode='deduction', node_budget=100)
    setup.controller.run(); complete(setup)
    assert 'consistency unknown' in setup.controller.status
    setup.settings[0] = SolverSettings(mode='deduction', node_budget=100)
    counter(setup, '0')
    setup.controller.run(); complete(setup)
    assert 'contradiction proven' in setup.controller.status


def test_real_worker_emits_analysis_without_a_gui_application(setup, monkeypatch):
    from recognition_lab.app.operations import OperationController, Worker

    monkeypatch.setattr(Worker, 'start', lambda self: None)
    operations = OperationController(lambda: setup.session.generation, lambda *args: None)
    setup.controller.operations = operations
    setup.controller.run()
    assert operations.active and setup.controller.current_result is None
    operations.worker.run()
    assert setup.controller.current_result is not None
    assert setup.controller.current_result.analysis.mode == 'deduction'


def test_ui_settings_preserve_global_count_and_budget():
    from recognition_lab.app.main_window import MainWindow

    control = SimpleNamespace(
        solver_mode=SimpleNamespace(currentData=lambda: 'auto'),
        solver_global_mines=SimpleNamespace(isChecked=lambda: False),
        solver_budget=SimpleNamespace(value=lambda: 123),
    )
    assert MainWindow.solver_settings(control) == SolverSettings('auto', False, 123)
    control.solver_global_mines = SimpleNamespace(isChecked=lambda: True)
    assert MainWindow.solver_settings(control) == SolverSettings('auto', True, 123)


def test_recognition_change_invalidates_only_affected_grid(setup):
    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    setup.controller.run(); first = complete(setup)
    setup.selection.select(b)
    setup.controller.run(); second = complete(setup)
    setup.selection.clear_cell_result(a)
    assert setup.controller.result_for(a) is None
    assert setup.controller.result_for(b) is second
    assert first is not second


def test_default_solver_settings():
    assert SolverSettings() == SolverSettings(mode='auto', use_global_mine_count=True, node_budget=10_000)


def test_overlay_tracks_displayed_grids_and_invalidations(setup):
    from recognition_lab.viewer.solver_visualization import draw_solver_overlay, visible_solver_results

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint): self.rects.append((rect.left(), rect.top(), rect.right(), rect.bottom()))

    a, b = (setup.selection.snapshot.geometry_id(i) for i in range(2))
    publish_changed_cell(setup)
    setup.controller.run()
    result = complete(setup)
    assert result.analysis.safe
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert canvas.rects
    setup.selection.select(b)
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert canvas.rects
    setup.selection.select(a)
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert canvas.rects
    setup.selection.clear_cell_result(a)
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert canvas.rects == []


def test_probability_overlay_tracks_settings_and_recognition_invalidation(setup):
    from recognition_lab.viewer.solver_visualization import draw_solver_overlay, visible_solver_results

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint): self.rects.append(rect)

    setup.settings[0] = SolverSettings(mode='probability', node_budget=100)
    setup.controller.run(); value = complete(setup)
    assert value.analysis.method == 'local_probability'
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert canvas.rects
    setup.controller.settings_changed()
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert not canvas.rects
    setup.controller.run(); complete(setup)
    setup.selection.clear_cell_result(setup.selection.geometry_id())
    canvas = Canvas()
    for visible in visible_solver_results(setup.controller):
        draw_solver_overlay(canvas, visible)
    assert not canvas.rects


def test_inspector_refresh_tracks_cells_grids_and_invalidation(setup):
    from recognition_lab.inspection.inspector_controller import InspectorController

    recorded = []
    inspector = SimpleNamespace(set_selection=lambda recognition, cell: None,
                                set_solver_details=lambda detail: recorded.append(detail))
    controller = SimpleNamespace(refresh_properties=lambda: None, session=setup.session,
                                 solver_controller=setup.controller, cell_inspector=inspector,
                                 image_inspector=SimpleNamespace(refresh=lambda: None))
    state = setup.selection
    a, b = (state.snapshot.geometry_id(i) for i in range(2))
    publish_changed_cell(setup)
    state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'
    setup.controller.run(); complete(setup)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'proven safe'
    state.select_cell(0, 0)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'revealed'
    state.select(b); state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'
    state.select(a); state.select_cell(0, 1)
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'proven safe'
    setup.controller.settings_changed()
    InspectorController.refresh(controller)
    assert recorded[-1].state == 'unavailable'


def test_solver_job_trace_hierarchy_and_auto_early_return(setup):
    from dataclasses import FrozenInstanceError

    publish_changed_cell(setup)
    setup.settings[0] = SolverSettings(mode='auto', node_budget=100)
    setup.controller.run(); value = complete(setup)
    trace = value.execution_trace
    assert trace.root.name == 'Solver analysis' and trace.root.status == 'completed'
    assert [span.name for span in trace.spans] == [
        'Solver analysis', 'Logical board conversion', 'Board analysis',
        'Basic constraint propagation', 'Component decomposition']
    assert trace.spans[1].parent_id == trace.root.id
    assert trace.spans[2].parent_id == trace.root.id
    assert trace.spans[3].parent_id == trace.spans[2].id
    assert trace.spans[4].parent_id == trace.spans[2].id
    with pytest.raises(FrozenInstanceError):
        trace.spans[0].name = 'changed'


def test_solver_performance_tree_timeline_and_multiple_grid_invalidation(setup):
    from recognition_lab.diagnostics.live_performance import LivePerformance
    from recognition_lab.diagnostics.timeline_layout import layout_trace

    state = setup.selection
    a, b = (state.snapshot.geometry_id(i) for i in range(2))
    setup.settings[0] = SolverSettings(mode='probability', use_global_mine_count=True, node_budget=0)
    setup.controller.run(); first = complete(setup)
    state.select(b)
    setup.controller.run(); second = complete(setup)
    assert setup.controller.results() == ((a, first), (b, second))
    assert first.execution_trace.id != second.execution_trace.id
    assert first.execution_trace.root.status == second.execution_trace.root.status == 'completed'
    assert first.analysis.status == 'budget_exhausted'
    assert [span.name for span in first.execution_trace.spans] == [
        'Solver analysis', 'Logical board conversion', 'Board analysis', 'Basic constraint propagation',
        'Component decomposition', 'Model counting', 'Model counting component 1', 'Local probability calculation']

    live = LivePerformance()
    for job, value in enumerate((first, second), 1):
        live.started(job, 'solver analysis', 1)
        live.published(job, 'solver', value, state)

    def view():
        values = tuple(value for _, value in setup.controller.results())
        return live.view(1, state, (), (), None, values)

    roots, traces = view()
    assert traces == (first.execution_trace, second.execution_trace)
    one, two = (root.measurements[0] for root in roots)
    assert one.duration_ms == first.duration_ms and two.duration_ms == second.duration_ms
    assert one.status == 'budget_exhausted'
    assert dict(one.details)['Requested mode'] == 'probability'
    assert dict(one.details)['Actual method'] == 'local_probability'
    assert dict(one.details)['Node budget per component'] == '0'
    assert dict(one.details)['Search nodes'] == '0'
    assert dict(one.details)['Search calls'] == '1'
    assert one.children[0].status == 'budget_exhausted'
    assert dict(one.children[0].details)['Variables'] == '3'
    for trace_node, trace in zip(roots, traces):
        assert trace_node.trace_id == trace.id and trace_node.span_id == trace.root.id
        events = [event for lane in layout_trace(trace) for event in lane.events]
        assert {event.span.id for event in events} == {span.id for span in trace.spans}
        assert trace_node.children[0].span_id == trace.spans[1].id

    state.clear_cell_result(a)
    roots, traces = view()
    assert traces == (second.execution_trace,) and roots[0].label == 'Solver analysis · Unrecorded'
    setup.controller.settings_changed()
    assert view() == ((), ())


def test_solver_contradiction_is_analysis_outcome_not_worker_failure(setup):
    from recognition_lab.diagnostics.performance_tree import execution_measurements

    counter(setup, '0')
    setup.settings[0] = SolverSettings(mode='deduction')
    setup.controller.run(); value = complete(setup)
    assert value.analysis.status == 'contradictory'
    assert value.execution_trace.root.status == 'completed'
    _, node = next(execution_measurements('solver', value))
    assert node.status == 'contradictory'
    assert dict(node.details)['Consistency'] == 'contradictory'
    assert [span.name for span in value.execution_trace.spans] == [
        'Solver analysis', 'Logical board conversion', 'Board analysis', 'Basic constraint propagation']


def test_solver_trace_tree_and_timeline_selection_sync_without_showing_widgets(setup, app):
    from recognition_lab.diagnostics.performance_panel import PerformancePanel
    from recognition_lab.diagnostics.timeline_panel import TimelinePanel
    from recognition_lab.diagnostics.performance_tree import trace_node
    from tests.support.qt import delete_widget

    setup.settings[0] = SolverSettings(mode='probability', node_budget=100)
    setup.controller.run(); result = complete(setup)
    trace = result.execution_trace
    panel, timeline = PerformancePanel(), TimelinePanel()
    try:
        panel.bind_timeline(timeline)
        panel.set_executions((trace_node(trace),), (trace,))
        target = next(span for span in trace.spans if span.name == 'Model counting component 1')
        panel.select_trace_span(trace.id, target.id)
        assert timeline.selected_identity == (trace.id, target.id)
        assert panel.inspector.title.text() == target.name
        root = trace.root
        timeline.span_selected.emit(trace.id, root.id)
        assert panel.inspector.title.text() == root.name
        assert panel.tree.currentItem().text(0).startswith(root.name)
        setup.controller.settings_changed()
        panel.set_executions((), ())
        assert timeline.active_trace_id is None and timeline.selected_identity is None
    finally:
        delete_widget(timeline)
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


@pytest.mark.parametrize('text,flags,total', [
    ('84', 15, 99), ('0', 0, 0), ('10', 0, 10), ('-2', 3, 1),
    ('-2', 1, None), ('101', 0, None), ('1:2', 0, None),
])
def test_recognized_global_count(setup, text, flags, total):
    from fractions import Fraction

    previous = setup.values[0]
    classes = np.full((10, 10), VISIBLE_CLASSES.index('hidden'))
    classes[5, 5] = VISIBLE_CLASSES.index('seven')
    classes.flat[:flags] = VISIBLE_CLASSES.index('flag')
    prediction = SimpleNamespace(**vars(previous.board))
    prediction.visible_predictions = classes
    prediction.extraction_valid = np.ones_like(classes, dtype=bool)
    prediction.rows = prediction.columns = 10
    publish(setup.selection, replace(previous, board=prediction))
    numeric = counter(setup, text)
    setup.settings[0] = SolverSettings(mode='probability')
    setup.controller.run()
    result = complete(setup)
    count = result.evidence.mine_count
    assert result.logical_board.total_mines == count.total == total
    if total is None:
        assert count.reason and count.numeric is None
        return
    assert count.numeric is numeric and count.counter == int(text) and count.placed_flags == flags
    assert all(cell == -1 for cell in result.logical_board.cells[0])
    if total < 7:
        assert result.analysis.status == 'contradictory'
    if total == 10:
        probabilities = dict(result.analysis.probabilities)
        assert probabilities[5, 4] == Fraction(7, 8)
        assert probabilities[0, 0] == Fraction(3, 91)
        setup.settings[0] = replace(setup.settings[0], use_global_mine_count=False)
        setup.controller.run()
        disabled = complete(setup)
        assert disabled.logical_board.total_mines is None
        assert dict(disabled.analysis.probabilities)[0, 0] is None
        assert disabled.evidence.mine_count.numeric is None
        assert disabled.evidence.mine_count.placed_flags is None
        counter(setup, '11')
        assert setup.controller.current_result is disabled


def test_counter_ownership_and_delayed_publication(setup):
    first = counter(setup, '1')
    second = counter(setup, '2', 5)
    counter(setup, '5', 2)
    setup.controller.run()
    a = complete(setup)
    assert a.evidence.mine_count is a.request.mine_count
    assert a.evidence.mine_count.numeric is first
    assert setup.controller.current_result is a
    counter(setup, '1')
    assert setup.controller.current_result is None
    setup.controller.run()
    a = complete(setup)
    setup.selection.select(setup.selection.snapshot.geometry_id(1))
    setup.controller.run()
    b = complete(setup)
    assert b.evidence.mine_count.numeric is second
    setup.controller.run()
    counter(setup, '3', 5)
    assert complete(setup).evidence.mine_count.numeric is second
    assert setup.controller.current_result is None
    assert setup.controller.result_for(a.request.identity) is a
    setup.pipeline.numeric_id += 1
    assert setup.controller.result_for(a.request.identity) is None


@pytest.mark.parametrize('setup', ['ambiguous'], indirect=True)
def test_ambiguous_counter_is_unavailable(setup):
    counter(setup, '1')
    counter(setup, '2', 7)
    setup.controller.run()
    result = complete(setup)
    assert result.logical_board.total_mines is None
    assert 'Ambiguous' in result.evidence.mine_count.reason


def test_same_frame_counter_with_new_flags(setup):
    from tests.support.numeric import numeric_value

    value = numeric_value(setup.image, setup.result, 6, '1')
    value.publish(setup.session.frame)
    publish_changed_cell(setup, state='flag')
    setup.selection.set_numeric_result(6, value)
    setup.controller.run()
    assert complete(setup).logical_board.total_mines == 2
    setup.session.replace_frame(Frame(setup.image.copy(), None, 'new'))
    assert setup.controller.current_result is None


def test_stale_counter_from_another_acquisition(setup):
    from tests.support.numeric import numeric_value

    old = grids_result(board())
    old.detections = list(setup.result.detections)
    value = numeric_value(setup.image, old, 6, '1')
    value.publish(Frame(setup.image, None, 'old'))
    publish_changed_cell(setup, state='flag')
    setup.selection.set_numeric_result(6, value)
    setup.controller.run()
    result = complete(setup)
    assert result.logical_board.total_mines is None
    assert result.evidence.mine_count.numeric is None


@pytest.mark.parametrize('setup', ['mapped'], indirect=True)
def test_counter_resolves_original_to_local_detection(setup):
    numeric = counter(setup, '2')
    setup.controller.run()
    result = complete(setup)
    assert result.evidence.cell.original_detection_index == 1
    assert numeric.original_detection_index == 7
    assert result.evidence.mine_count.numeric is numeric
    assert result.logical_board.total_mines == 2


@pytest.mark.parametrize('setup', ['refresh'], indirect=True)
@pytest.mark.parametrize('text,flags,total', [('84', 15, 99), ('10', 0, 10), ('101', 0, None)])
def test_carried_count_without_prior_consumption(setup, text, flags, total):
    from fractions import Fraction
    from tests.integration.test_geometry_recapture import frame

    def publish_flags(n):
        prediction = SimpleNamespace(**vars(setup.values[0].board))
        classes = np.full((10, 10), VISIBLE_CLASSES.index('hidden'))
        classes[5, 5] = VISIBLE_CLASSES.index('seven')
        classes.flat[:n] = VISIBLE_CLASSES.index('flag')
        prediction.visible_predictions = classes
        prediction.extraction_valid = np.ones_like(classes, dtype=bool)
        prediction.rows = prediction.columns = 10
        result = setup.session.result
        return publish(setup.selection, recognition(setup.session.frame.image, result, result.grids[0], prediction))

    original = publish_flags(flags)
    numeric = counter(setup, text)
    setup.settings[0] = SolverSettings(mode='probability', use_global_mine_count=False)
    for n in (18, 20):
        setup.session.refresh_frame(frame())
        publish_flags(n)
        assert not setup.selection.numeric_results
        carried = setup.session.selected_mine_count()
        assert carried.total == total
        if total is not None:
            assert carried.original_cell is original.evidence and carried.numeric is numeric
            assert carried.placed_flags == flags
        setup.controller.run()
        disabled = complete(setup)
        assert disabled.logical_board.total_mines is None
        assert disabled.request.mine_count.numeric is disabled.evidence.mine_count.placed_flags is None
        assert disabled.request.mine_count.original_cell is disabled.evidence.mine_count.original_cell is None
        assert dict(disabled.analysis.probabilities)[0, 0] is None
    setup.settings[0] = SolverSettings(mode='probability')
    setup.controller.run()
    result = complete(setup)
    count = result.evidence.mine_count
    assert result.logical_board.total_mines == count.total == total
    if total is None:
        assert count.numeric is None
        return
    assert count.carried and count.original_cell is original.evidence and count.numeric is numeric
    assert count.placed_flags == flags and count.counter == int(text)
    if total == 10:
        probabilities = dict(result.analysis.probabilities)
        assert probabilities[5, 4] == Fraction(7, 8)
        assert probabilities[0, 0] == Fraction(3, 91)
    setup.pipeline.numeric_id += 1
    assert setup.controller.current_result is None


@pytest.mark.parametrize('setup', ['refresh'], indirect=True)
def test_refresh_preserves_only_selected_original_grid(setup):
    from tests.integration.test_geometry_recapture import frame

    counter(setup, '1')
    second = counter(setup, '2', 5)
    setup.selection.select(setup.selection.snapshot.geometry_id(1))
    setup.session.refresh_frame(frame())
    result = setup.session.result
    assert result.geometry_indices == (1,) and result.detection_indices == (1,)
    publish(setup.selection, recognition(setup.session.frame.image, result, result.grids[0], board(offset=10)))
    count = setup.session.selected_mine_count()
    assert count.numeric is second and count.original_cell is setup.values[1].evidence
    assert count.total == 2
    setup.session.replace_frame(frame())
    assert setup.session.selected_mine_count() is None


@pytest.mark.parametrize('setup', ['refresh'], indirect=True)
@pytest.mark.parametrize('restored', [False, True])
def test_carried_numeric_model_lifetime(setup, restored):
    from tests.integration.test_geometry_recapture import frame

    numeric = counter(setup, '2')
    pipeline = setup.pipeline
    model = pipeline.numeric
    if restored:
        setup.selection.restore(setup.result, {0: setup.values[0]}, setup.selection.numeric_results.copy(), 'completed')
        setup.selection.select(setup.selection.snapshot.geometry_id(0))
        pipeline.numeric = pipeline.numeric_id = None
    original = setup.session.selected_mine_count()
    assert original.restored is restored and original.numeric is numeric
    setup.session.refresh_frame(frame())
    result = setup.session.result
    prediction = board()
    prediction.extraction_valid[:] = True
    prediction.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
    publish(setup.selection, recognition(setup.session.frame.image, result, result.grids[0], prediction))
    count = setup.session.selected_mine_count()
    assert count.carried and count.numeric is numeric
    setup.controller.run()
    pipeline.numeric = pipeline.numeric_id = None
    assert setup.session.selected_mine_count().total == (2 if restored else None)
    pipeline.numeric, pipeline.numeric_id = object(), 5
    assert setup.session.selected_mine_count().total == (2 if restored else None)
    analysis = complete(setup)
    assert setup.controller.current_result is (analysis if restored else None)
    pipeline.numeric, pipeline.numeric_id = model, numeric.model_id
    assert setup.session.selected_mine_count() == count
    setup.controller.run()
    assert complete(setup).evidence.mine_count == count
