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
from recognition_lab.diagnostics.performance_tree import performance_nodes, trace_nodes
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition
from tests.support.recognition import recognition_controller, recognition_session


def test_refresh_selection_is_not_inspector_selection_and_is_grid_scoped():
    image, pipeline = object(), cell_pipeline()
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
    image = Image.new('RGB', (32, 20))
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
    controller.run_incremental_cells()
    original = complete(pending)
    pipeline.cell_batch_policy = EncoderBatchPolicy(buckets=(4,))
    assert state.cell_result is original
    state.select_refresh_cell(0, 1)
    controller.run_incremental_cells()
    # A pending worker must use the policy captured when its job was submitted.
    pipeline.cell_batch_policy = EncoderBatchPolicy('native')
    refreshed = complete(pending)
    assert original.incremental_session is refreshed.incremental_session
    assert refreshed.board.incremental_workload.reused_slots == 5
    report = performance_report(result, cell=refreshed)
    assert all(label in report for label in ('Batch policy: bucketed', 'Selected bucket: 4',
               'Requested encoder inputs: 1', 'Physical encoder inputs: 4', 'Padded encoder inputs: 3',
               'Batch utilization: 25.00%', 'Normalized inputs: 1', 'Content classified slots: 1'))
    cell = next(n for n in performance_nodes(result, (refreshed,)) if n.key == 'cells').children[0]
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
    root = trace_nodes([trace]).children[0]
    node = next(n for n in root.children if n.label == 'Forward (synchronized)')
    call = next(n for n in node.children if n.label == encoder.name)
    assert dict(call.details)['Padded encoder inputs'] == '3'
    controller.run_incremental_cells()
    native = complete(pending)
    assert native.board.incremental_workload.batch_policy == 'native'
    assert not any(s.name == pad.name for s in native.execution_trace.spans)


def test_incremental_jobs_capture_selection_reuse_session_and_report_workload():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_incremental_cells()
    first = complete(pending)
    assert state.cell_result is first
    assert first.board.incremental_workload.encoded_slots == 6
    assert first.incremental_session is not None
    initial = next(n for n in performance_nodes(result, (first,)) if n.key == 'cells').children[0]
    setup_stage = next(n for n in initial.children if n.key == 'change_detection')
    assert setup_stage.inputs == 0 and setup_stage.measurement == 'Host wall time'
    state.select_refresh_cell(0, 0)
    state.select_refresh_cell(1, 1, extend=True)
    controller.run_incremental_cells()
    assert state.cell_result is None and state.refresh_cells == ()
    second = complete(pending)
    assert state.cell_result is second and second.incremental_session is first.incremental_session
    assert state.refresh_cells == ((0, 0), (0, 1), (1, 0), (1, 1))
    work = second.board.incremental_workload
    assert (work.encoded_slots, work.reused_slots, work.context_slots, work.content_classified_slots) == (4, 2, 6, 4)
    assert work.changed_indices == ()
    np.testing.assert_allclose(first.board.visible_probabilities, second.board.visible_probabilities, atol=1e-6)
    assert 'encoded 4/6, reused 2' in second.summary()
    report = performance_report(result, cell=second)
    assert all(label in report for label in ('Physical encoder inputs: 4', 'Normalized inputs: 4', 'Extracted slots: 6',
                                             'Change detection', 'Prediction materialization: Fresh model outputs'))
    cell = next(n for n in performance_nodes(result, (second,)) if n.key == 'cells').children[0]
    forward = next(n for n in cell.children if n.key == 'forward')
    assert (cell.inputs, cell.passes, forward.inputs, forward.passes) == (4, 1, 4, 1)
    assert dict(cell.details)['Context slots'] == '6'
    span = next(s for s in second.execution_trace.spans if s.name == 'Cell encoder forward (host call)')
    assert (span.inputs, span.passes) == (4, 1)
    state.clear_refresh_cells()
    controller.run_incremental_cells()
    third = complete(pending)
    assert third.board.incremental_workload.encoder_calls == 0
    assert not any(s.passes for s in third.execution_trace.spans)
    names = {s.name for s in third.execution_trace.spans}
    assert {'Compare extracted cell inputs', 'Copy cached CPU predictions'} <= names
    assert {'Decoding', 'Forward (synchronized)', 'Input preparation'}.isdisjoint(names)
    cell = next(n for n in performance_nodes(result, (third,)) if n.key == 'cells').children[0]
    assert (cell.inputs, cell.passes) == (0, 0)
    stages = {node.key: node for node in cell.children}
    assert (stages['extraction'].inputs, stages['change_detection'].inputs, stages['input_preparation'].inputs) == (6, 6, 0)
    assert 'dirty mask read' in stages['change_detection'].measurement
    assert sum(n.duration_ms for n in cell.children) == pytest.approx(cell.duration_ms)
    assert {node.key for node in cell.children if node.status == 'skipped'} == {
        'input_preparation', 'forward', 'decoding'}
    assert 'Prediction materialization: Cached CPU copies' in performance_report(result, cell=third)
    controller.run_cells()
    normal = complete(pending)
    assert normal.incremental_session is None and normal.board.incremental_workload is None


def test_per_grid_sessions_and_obsolete_completion():
    controller, pipeline, state, result, pending, logs = setup()
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    controller.run_incremental_cells()
    first = complete(pending)
    state.select(b)
    controller.run_incremental_cells()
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
    controller.run_incremental_cells()
    controller.session.replace_frame(Frame(Image.new('RGB', (32, 20)), None, 'new'))
    complete(pending)
    assert state.refresh_cells == () and not state.cell_results()
    assert 'Obsolete' in logs[-1][2]


def test_pipeline_rejects_foreign_incremental_model():
    controller, pipeline, state, result, pending, _ = setup()
    controller.run_incremental_cells()
    first = complete(pending)
    spec = pipeline.cell.spec
    pipeline.cell = LoadedModel(create_model(spec), spec, pipeline.cell.metadata)
    with pytest.raises(ValueError, match='different model load'):
        pipeline.recognize_cells(first.source_image, result, first.grid, incremental=True,
                                 session=first.incremental_session)
