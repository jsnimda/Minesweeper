"""Cell refresh selection, guarded jobs, and profiler accounting without Qt."""
from types import SimpleNamespace

from PIL import Image
import numpy as np
import pytest
import torch

from cell_recognition.checkpoints import LoadedModel, TORCH_EXTRACTOR
from cell_recognition.encoder_batch import EncoderBatchPolicy
from cell_recognition.models import ModelSpec, create_model
from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
from recognition_lab.capture.frame import Frame
from recognition_lab.diagnostics.performance_report import performance_report
from recognition_lab.diagnostics.performance_tree import execution_measurements, trace_node
from recognition_lab.diagnostics.live_performance import LivePerformance
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition
from tests.support.recognition import recognition_controller, recognition_session


def test_refresh_selection_is_not_inspector_selection_and_is_grid_scoped():
    image, pipeline = np.zeros((20, 32, 3), dtype=np.uint8), cell_pipeline()
    predictions = board(), board(offset=10)
    result = grids_result(*predictions)
    session = recognition_session(image, result)
    controller = recognition_controller(session, pipeline, SimpleNamespace(active=False))
    state = session.selection
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    for g, pred in zip(result.grids, predictions):
        publish(state, recognition(image, result, g, pred))
    state.select(a)
    assert state.select_cell(0, 2)
    assert state.select_refresh_cell(0, 0)
    assert state.select_refresh_cell(1, 1, extend=True)
    assert state.refresh_cells == ((0, 0), (0, 1), (1, 0), (1, 1))
    assert state.selected_cell == (0, 2)
    assert state.select_refresh_cell(0, 1)
    assert state.refresh_cells == ((0, 0), (1, 0), (1, 1))
    assert not state.select_refresh_cell(-1, 0)
    state.select(state.snapshot.node(a).children[-1].id)
    assert len(state.refresh_cells) == 3
    state.select(b)
    assert state.refresh_cells == () and state.selected_cell is None
    assert state.select_refresh_cell(1, 2)
    state.select(a)
    assert state.refresh_cells == () and len(state.cell_results()) == 2
    state.select_refresh_cell(0, 0)
    controller.invalidate_model_results('cell')
    assert state.refresh_cells == () and not state.cell_results()


def setup():
    image = np.array(Image.new('RGB', (32, 20)))
    pipeline = cell_pipeline()
    spec = ModelSpec(architecture=ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
    torch.manual_seed(0)
    pipeline.cell = LoadedModel(create_model(spec), spec,
                                {'extraction_implementation': TORCH_EXTRACTOR,
                                 'preprocessing': {'extraction_method': 'hybrid'}})
    result = grids_result(board(), board(offset=12))
    session = recognition_session(image, result)
    pending, logs = [], []
    operations = SimpleNamespace(active=False, current_job=1,
                                 start_worker=lambda fn, done, **kw: pending.append((fn, done)))
    controller = recognition_controller(session, pipeline, operations,
                                        log_event=lambda *args: logs.append(args))
    state = session.selection
    state.select(state.snapshot.geometry_id(0))
    return controller, pipeline, state, result, pending, logs


def complete(pending):
    action, done = pending.pop()
    value = action()
    done(value)
    return value


def test_bucketed_operation_reports_physical_forward_and_retains_logical_counts():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_cells()
    original = complete(pending)
    pixels = original.source_image.copy()
    pixels[2, 6] = (255, 255, 255)
    controller.session.continue_frame(Frame(pixels, None, 'continued'))
    pipeline.cell_batch_policy = EncoderBatchPolicy(buckets=(4,))
    assert state.cell_result.incremental_session is original.incremental_session
    state.select_refresh_cell(0, 1)
    controller.run_incremental_cells()
    # A pending worker must use the policy captured when its job was submitted.
    pipeline.cell_batch_policy = EncoderBatchPolicy('native')
    refreshed = complete(pending)
    assert original.incremental_session is refreshed.incremental_session
    assert refreshed.board.incremental_workload.reused_slots == 5
    report = performance_report(refreshed.source_result, cell=refreshed)
    assert all(label in report for label in ('Batch policy: bucketed', 'Selected bucket: 4',
               'Logical encoder inputs: 1', 'Physical encoder inputs: 4', 'Padded encoder inputs: 3',
               'Batch utilization: 25.00%', 'Normalized inputs: 1', 'Content classified slots: 1'))
    cell = next(execution_measurements('cell', refreshed))[1]
    forward = next(n for n in cell.children if n.key == 'forward')
    assert (cell.inputs, forward.inputs, forward.passes) == (1, 4, 1)
    assert sum(n.duration_ms for n in cell.children) == pytest.approx(cell.duration_ms)
    assert dict(forward.details)['Physical encoder inputs'] == '4'
    trace = refreshed.execution_trace
    encoder, = [s for s in trace.spans if s.passes]
    assert (encoder.inputs, encoder.logical_inputs, encoder.padded_inputs) == (4, 1, 3)
    assert encoder.batch_policy == 'bucketed' and encoder.bucket_size == 4
    pad, = [s for s in trace.spans if s.name == 'Pad cell encoder inputs']
    assert pad.inputs == 3 and pad.parent_id == encoder.parent_id and pad.end_ns <= encoder.start_ns
    root = trace_node(trace)
    node = next(n for n in root.children if n.label == 'Forward (synchronized)')
    call = next(n for n in node.children if n.label == encoder.name)
    assert dict(call.details)['Padded encoder inputs'] == '3'
    controller.run_incremental_cells()
    native = complete(pending)
    assert native.board.incremental_workload.batch_policy == 'native'
    assert not any(s.name == pad.name for s in native.execution_trace.spans)


def test_update_requires_recognition_and_selection_and_never_falls_back():
    controller, pipeline, state, result, pending, _ = setup()
    warnings = []
    controller.warn = lambda *args: warnings.append(args)
    controller.run_incremental_cells()
    assert 'Recognize cells' in warnings[-1][1] and not pending
    controller.run_cells()
    initial = complete(pending)
    controller.run_incremental_cells()
    assert 'selected cell' in warnings[-1][1] and not pending and state.cell_result is initial
    with pytest.raises(ValueError, match='Recognize cells'):
        pipeline.recognize_cells(initial.source_image, result, initial.grid, cells=[(0, 1)])
    with pytest.raises(ValueError, match='Select'):
        pipeline.recognize_cells(initial.source_image, result, initial.grid, cells=[], session=initial.incremental_session)


def test_incremental_jobs_capture_selection_reuse_session_and_report_workload():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_cells()
    first = complete(pending)
    assert state.cell_result is first
    assert first.board.incremental_workload.encoded_slots == 6
    assert first.incremental_session is not None
    initial = next(execution_measurements('cell', first))[1]
    setup_stage = next(n for n in initial.children if n.key == 'change_detection')
    assert setup_stage.inputs == 0 and setup_stage.status == 'skipped'
    assert not any(s.name == 'Compare selected inputs' for s in first.execution_trace.spans)
    state.select_refresh_cell(0, 0)
    state.select_refresh_cell(1, 1, extend=True)
    assert not controller.cell_prerequisites(incremental=True)
    controller.run_incremental_cells()
    assert state.cell_result is None and state.refresh_cells == ()
    second = complete(pending)
    assert state.cell_result is second and second.incremental_session is first.incremental_session
    assert state.refresh_cells == ((0, 0), (0, 1), (1, 0), (1, 1))
    work = second.board.incremental_workload
    assert work.requested_indices == (0, 1, 3, 4)
    assert (work.encoded_slots, work.reused_slots, work.context_slots, work.content_classified_slots) == (0, 6, 0, 0)
    assert work.changed_indices == ()
    np.testing.assert_array_equal(first.board.visible_probabilities, second.board.visible_probabilities)
    assert 'encoded 0/6, reused 6' in second.summary()
    report = performance_report(result, cell=second)
    assert all(label in report for label in ('Physical encoder inputs: 0', 'Normalized inputs: 0', 'Extracted slots: 4',
               'Compared slots: 4', 'Changed requested slots: 0', 'Verified unchanged slots: 4', 'Unrequested slots: 2',
               'Forward (skipped)', 'Prediction materialization: Cached CPU copies'))
    spans = {s.name: s for s in second.execution_trace.spans}
    assert spans['Extraction'].inputs == spans['Compare selected inputs'].inputs == 4
    assert not any(s.passes for s in spans.values())
    assert {'Decoding', 'Forward (synchronized)', 'Input preparation'}.isdisjoint(spans)
    cell = next(execution_measurements('cell', second))[1]
    assert (cell.inputs, cell.passes) == (0, 0)
    stages = {node.key: node for node in cell.children}
    assert (stages['extraction'].inputs, stages['change_detection'].inputs, stages['input_preparation'].inputs) == (4, 4, 0)
    assert sum(n.duration_ms for n in cell.children) == pytest.approx(cell.duration_ms)
    assert {node.key for node in cell.children if node.status == 'skipped'} == {
        'input_preparation', 'forward', 'decoding'}
    controller.run_cells()
    normal = complete(pending)
    assert normal.incremental_session is not first.incremental_session


def test_per_grid_sessions_and_obsolete_completion():
    controller, pipeline, state, result, pending, logs = setup()
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    controller.run_cells()
    first = complete(pending)
    state.select(b)
    controller.run_cells()
    second = complete(pending)
    assert second.incremental_session is not first.incremental_session
    state.select(a)
    state.select_refresh_cell(0, 1)
    controller.run_incremental_cells()
    state.select(b)
    state.select_refresh_cell(1, 2)
    updated = complete(pending)
    assert updated.incremental_session is first.incremental_session
    assert state.refresh_cells == ((1, 2),) and state.cell_result is second
    assert state.cell_result_for(a) is updated
    state.select(a)
    state.select_refresh_cell(0, 2)
    controller.run_incremental_cells()
    controller.session.replace_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'new'))
    complete(pending)
    assert state.refresh_cells == () and not state.cell_results()
    assert 'Obsolete' in logs[-1][2]


def test_pipeline_rejects_foreign_incremental_model():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_cells()
    first = complete(pending)
    spec = pipeline.cell.spec
    pipeline.cell = LoadedModel(create_model(spec), spec, pipeline.cell.metadata)
    with pytest.raises(ValueError, match='Recognize cells'):
        pipeline.recognize_cells(first.source_image, result, first.grid, cells=[(0, 0)],
                                 session=first.incremental_session)


def test_continue_frame_retains_only_selected_session_and_updates_new_image():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_cells()
    first = complete(pending)
    state.select(state.snapshot.geometry_id(1))
    controller.run_cells()
    complete(pending)
    state.select(state.snapshot.geometry_id(0))
    state.numeric_results[2] = object()
    state.numeric_status = 'completed'
    state.dense_prediction = object()
    frame = Frame(np.array(Image.new('RGB', (32, 20), 'white')), None, 'continued')
    generation = controller.session.generation
    live = LivePerformance()
    live.started(1, 'cell recognition', generation)
    live.published(1, 'cell', first, state)
    assert live.view(generation, state, (first,), (), None, ())[0]
    controller.session.continue_frame(frame)
    carried = state.cell_result
    assert controller.session.generation == generation + 1
    assert carried.incremental_session is first.incremental_session
    assert carried.board is first.board and carried.carried_forward
    assert carried.grid.compact_result is first.grid.compact_result
    assert len(state.snapshot.result.grids) == len(state.snapshot.result.detections) == 1
    assert len(state.cell_results()) == 1 and not state.numeric_results
    assert state.numeric_status == 'not_attempted' and state.dense_prediction is None
    assert live.view(controller.session.generation, state, (carried,), (), None, ()) == ((), ())
    assert 'CELL RECOGNITION' not in performance_report(state.snapshot.result, carried.grid, carried)
    state.select_refresh_cell(0, 1)
    controller.run_incremental_cells()
    updated = complete(pending)
    assert updated.source_image is frame.image and not updated.carried_forward
    assert updated.incremental_session is first.incremental_session
    assert updated.board.incremental_workload.changed_indices == (1,)


def test_continue_rejections_preserve_state():
    controller, _, state, _, pending, _ = setup()
    session = controller.session
    frame = session.frame
    generation = session.generation
    snapshot = state.snapshot
    with pytest.raises(ValueError, match='initialized'):
        session.continue_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'missing'))
    assert (session.frame, session.generation, state.snapshot) == (frame, generation, snapshot)
    controller.run_cells()
    previous = complete(pending)
    with pytest.raises(ValueError, match='dimensions'):
        session.continue_frame(Frame(np.array(Image.new('RGB', (33, 20))), None, 'wrong'))
    assert (session.frame, session.generation, state.snapshot, state.cell_result) == (frame, generation, snapshot, previous)


def test_continuation_rejects_obsolete_worker_delivery():
    controller, _, state, _, pending, logs = setup()
    controller.run_cells()
    first = complete(pending)
    state.select(state.snapshot.geometry_id(1))
    controller.run_cells()
    state.select(state.snapshot.geometry_id(0))
    controller.session.continue_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'new'))
    carried = state.cell_result
    complete(pending)
    assert state.cell_result is carried and carried.incremental_session is first.incremental_session
    assert len(state.cell_results()) == 1 and 'Obsolete' in logs[-1][2]


def test_carried_status_distinguishes_partial_and_full_recognition():
    controller, _, state, _, pending, _ = setup()
    controller.run_cells()
    complete(pending)
    controller.session.continue_frame(Frame(np.array(Image.new('RGB', (32, 20), 'white')), None, 'continued'))
    assert 'Carried forward' in state.cell_status
    state.select_refresh_cell(0, 0)
    controller.run_incremental_cells()
    complete(pending)
    assert 'Unrequested cell predictions carried forward' in state.cell_status
    controller.run_cells()
    complete(pending)
    assert 'carried forward' not in state.cell_status.lower()
    for row in range(2):
        for column in range(3):
            if (row, column) not in state.refresh_cells:
                state.select_refresh_cell(row, column)
    controller.run_incremental_cells()
    complete(pending)
    assert 'carried forward' not in state.cell_status.lower()
