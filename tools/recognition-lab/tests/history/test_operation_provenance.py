from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest

from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
from recognition_lab.history.recording import HistoryRecorder
from recognition_lab.history.recognition import RecognitionExecutionRecorder
from recognition_lab.history.resolution import resolve_workflow_result
from recognition_lab.history.visualization import prepare_visualization, visualization_key
from recognition_lab.recognition.results import CompleteRecognition, Crop, Detection, RecognitionResult
from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
from tests.support.cells import board, grids_result, recognition


def span(i, parent, name, status='completed'):
    return TraceSpan(i, parent, name, i * 10 + 1, i * 10 + 8, 1, 'worker', status)


def setup():
    recorder = HistoryRecorder()
    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'image')
    context = recorder.record_file(frame, 'board.png')
    logs = []
    tracker = RecognitionExecutionRecorder(recorder, lambda *args: logs.append(args))
    return recorder, frame, context, tracker, logs


def numeric(index, text):
    return NS(detection_index=index, inference=NS(text=text, original_size=(4, 4), input_size=(8, 8), frame_path=(1,)),
              crop=Crop((1, 2, 3, 4), False), model_id=4)


def test_run_all_producers_data_flow_and_numeric_identity():
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    prediction = board()
    result = grids_result(prediction)
    candidate = result.grids[0].compact_result.candidate_geometry
    candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
    result.detections.append(Detection('mine_counter', .9, (0, 0, 4, 4)))
    cell = recognition(frame.image, result, result.grids[0], prediction)
    result.execution_trace = ExecutionTrace('trace', (
        span(0, None, 'Run All'), span(1, 0, 'Detection stage'), span(2, 0, 'Geometry stage'),
        span(3, 0, 'Numeric recognition stage'), span(4, 3, 'timer (detection 2)'),
        span(5, 3, 'mine_counter (detection 3)'), span(6, 0, 'Cell recognition stage')))
    outcome = CompleteRecognition(result, 'completed', cell_results={cell.grid.detection_index: cell}, numeric_results={2: numeric(2, '9'), 1: numeric(1, '8')})
    tracker.record_result(1, 'all', outcome)
    tracker.succeeded(op)
    execution, = store.children(context.id)
    operations = store.children(execution.id)
    by_name = {item.name: item for item in operations}
    artifacts = store.execution_output_artifacts(execution.id)
    by_type = {}
    for artifact in artifacts:
        by_type.setdefault(artifact.artifact_type, []).append(artifact)
    link, = execution.recognition_results
    assert link.role == 'default' and link.disposition == 'accepted'
    assert set(link.artifact_ids) == {artifact.id for artifact in artifacts
                                      if artifact.artifact_type != 'recognition_trace'}
    assert link.source_id == store.initial_artifacts(context.id)[0].id
    assert set(by_type) == {'recognition_trace', 'recognition_detection', 'recognition_geometry', 'recognition_numeric', 'recognition_cells'}
    assert store.artifact_producer(by_type['recognition_trace'][0].id) == execution
    detection = by_type['recognition_detection'][0]
    geometry = by_type['recognition_geometry'][0]
    assert store.artifact_producer(detection.id) == by_name['Detection stage']
    assert store.artifact_producer(geometry.id) == by_name['Geometry stage']
    assert recorder.repository.payload(detection.id).grids == ()
    assert recorder.repository.payload(geometry.id).detections == ()
    values = {recorder.repository.payload(a.id).text: store.artifact_producer(a.id).name for a in by_type['recognition_numeric']}
    assert values == {'9': 'mine_counter (detection 3)', '8': 'timer (detection 2)'}
    image, = store.input_artifacts(execution.id)
    for stage in operations:
        assert image in store.input_artifacts(stage.id)
    geom = by_name['Geometry stage']
    cell_stage = by_name['Cell recognition stage']
    numeric_stage = by_name['timer (detection 2)']
    assert detection in store.input_artifacts(geom.id)
    assert detection in store.input_artifacts(numeric_stage.id)
    assert {detection.id, geometry.id} <= {a.id for a in store.input_artifacts(cell_stage.id)}
    assert set(store.predecessors(cell_stage.id)) == {by_name['Detection stage'], geom}
    assert set(store.predecessors(numeric_stage.id)) == {by_name['Detection stage']}
    assert numeric_stage not in store.predecessors(cell_stage.id)
    assert not logs


def test_fallback_and_trace_failure_leave_execution_producers():
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    result = RecognitionResult([Detection('timer', .9, (0., 0., 2., 2.))])
    outcome = CompleteRecognition(result, 'no_model', numeric_results={0: numeric(0, '7')})
    tracker.record_result(1, 'all', outcome)
    tracker.succeeded(op)
    execution, = store.children(context.id)
    artifacts = store.execution_output_artifacts(execution.id)
    assert [a.artifact_type for a in artifacts] == ['recognition_detection', 'recognition_numeric_aggregate']
    assert all(store.artifact_producer(a.id) == execution for a in artifacts)
    assert recorder.repository.payload(artifacts[1].id).results[0].text == '7'
    assert store.children(execution.id) == ()
    assert not logs


def test_failed_operation_registration_falls_back_and_preserves_live_status(monkeypatch):
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    op = NS(job=1, label='yolo recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    monkeypatch.setattr(store, 'create_operation', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('stage failed')))
    result = RecognitionResult([Detection('grid', .8, (1., 2., 3., 4.))],
                               execution_trace=ExecutionTrace('trace', (span(0, None, 'Detection API'),)))
    tracker.record_result(1, 'yolo', result)
    tracker.succeeded(op)
    execution, = store.children(context.id)
    artifacts = store.execution_output_artifacts(execution.id)
    assert execution.status == Lifecycle.COMPLETED
    assert [a.artifact_type for a in artifacts] == ['recognition_trace', 'recognition_detection']
    assert all(a.producer_id == execution.id for a in artifacts)
    assert logs


@pytest.mark.parametrize(('kind', 'label', 'span_name', 'artifact_type'), [
    ('yolo', 'yolo recognition', 'Detection API', 'recognition_detection'),
    ('geometry', 'geometry recognition', 'Geometry API', 'recognition_geometry'),
    ('cell', 'cell recognition', 'Cell recognition API', 'recognition_cells'),
    ('numeric', 'numeric recognition', 'Numeric recognition API', 'recognition_numeric'),
])
def test_individual_operation_producers(kind, label, span_name, artifact_type):
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    operation = NS(job=1, label=label, history_configuration=lambda: {'cell': {'incremental': False}})
    tracker.started(operation, frame)
    trace = ExecutionTrace('trace', (span(0, None, span_name),))
    if kind in ('yolo', 'geometry'):
        result = RecognitionResult([Detection('grid', .8, (1., 2., 3., 4.))], execution_trace=trace)
    elif kind == 'cell':
        prediction = board()
        source = grids_result(prediction)
        result = replace(recognition(frame.image, source, source.grids[0], prediction), execution_trace=trace)
    else:
        result = numeric(0, '2')
        result.execution_trace = trace
    tracker.record_result(1, kind, result)
    tracker.succeeded(operation)
    execution, = store.children(context.id)
    stage, = store.children(execution.id)
    refs = store.execution_output_artifacts(execution.id)
    target, = (a for a in refs if a.artifact_type == artifact_type)
    assert target.producer_id == stage.id
    assert store.input_artifacts(stage.id) == store.input_artifacts(execution.id)
    assert [a.artifact_type for a in store.output_artifacts(execution.id)] == ['recognition_trace']
    assert not logs


def test_carried_cell_not_registered_and_ambiguous_numeric_is_aggregated():
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    result = RecognitionResult([Detection('timer', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'),
        span(1, 0, 'Detection stage'), span(2, 0, 'Numeric recognition stage'),
        span(3, 2, 'timer (detection 1)'), span(4, 2, 'timer (detection 1)')))
    cell = NS(carried_forward=True, grid=NS(detection_index=0))
    tracker.record_result(1, 'all', CompleteRecognition(result, 'completed', cell_results={cell.grid.detection_index: cell}, numeric_results={0: numeric(0, '5')}))
    tracker.succeeded(op)
    execution, = store.children(context.id)
    artifacts = store.execution_output_artifacts(execution.id)
    assert [a.artifact_type for a in artifacts] == ['recognition_trace', 'recognition_detection', 'recognition_numeric_aggregate']
    assert artifacts[-1].producer_id == execution.id


def test_relationship_failure_does_not_change_work_outcomes(monkeypatch):
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    result = RecognitionResult([Detection('timer', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Detection stage'),
        span(2, 0, 'Numeric recognition stage'), span(3, 2, 'timer (detection 1)')))
    monkeypatch.setattr(store, 'add_dependency', lambda *args: (_ for _ in ()).throw(ValueError('dependency failed')))
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_model', numeric_results={0: numeric(0, '5')}))
    tracker.succeeded(op)
    execution, = store.children(context.id)
    assert execution.status == Lifecycle.COMPLETED
    assert all(child.status == Lifecycle.COMPLETED for child in store.children(execution.id))
    assert any('dependency failed' in line[2] for line in logs)
    assert len(store.execution_output_artifacts(execution.id)) == 3


def test_execution_terminal_retry_does_not_duplicate_outputs_or_inputs(monkeypatch):
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    job = NS(job=1, label='yolo recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('grid', .8, (1., 2., 3., 4.))],
                               execution_trace=ExecutionTrace('trace', (span(0, None, 'Detection API'),)))
    tracker.record_result(1, 'yolo', result)
    execution, = store.children(context.id)
    before = store.execution_output_artifacts(execution.id)
    operation, = store.children(execution.id)
    inputs = store.input_artifacts(operation.id)
    original = store.transition
    failures = []
    def transition(identity, status, *, outcome=None):
        if identity == execution.id and status == Lifecycle.COMPLETED and not failures:
            failures.append(identity)
            raise ValueError('retry')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', transition)
    tracker.succeeded(job)
    tracker.finished()
    assert store.get(execution.id).status == Lifecycle.COMPLETED
    assert store.execution_output_artifacts(execution.id) == before
    assert store.input_artifacts(operation.id) == inputs
    assert len(store.children(execution.id)) == 1


def test_failed_stages_consume_known_inputs_without_producing_results():
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    prediction = board()
    result = grids_result(prediction)
    candidate = result.grids[0].compact_result.candidate_geometry
    candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'),
        span(1, 0, 'Detection stage'), span(2, 0, 'Geometry stage'),
        span(3, 0, 'Numeric recognition stage'), span(4, 3, 'timer (detection 2)', 'failed'),
        span(5, 0, 'Cell recognition stage', 'failed')))
    tracker.record_result(1, 'all', CompleteRecognition(result, 'failed', error='cell failed',
                                                           numeric_errors={1: ('failed', 'detail')}))
    tracker.succeeded(job)
    execution, = store.children(context.id)
    stages = {stage.name: stage for stage in store.children(execution.id)}
    outputs = store.execution_output_artifacts(execution.id)
    detection = next(a for a in outputs if a.artifact_type == 'recognition_detection')
    geometry = next(a for a in outputs if a.artifact_type == 'recognition_geometry')
    cell = stages['Cell recognition stage']
    numeric_stage = stages['timer (detection 2)']
    assert cell.status == numeric_stage.status == Lifecycle.FAILED
    assert {detection, geometry} <= set(store.input_artifacts(cell.id))
    assert detection in store.input_artifacts(numeric_stage.id)
    assert set(store.predecessors(cell.id)) == {stages['Detection stage'], stages['Geometry stage']}
    assert store.predecessors(numeric_stage.id) == (stages['Detection stage'],)
    assert store.output_artifacts(cell.id) == store.output_artifacts(numeric_stage.id) == ()


def test_failed_geometry_consumes_detection_and_skipped_work_has_no_inputs():
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('grid', .9, (0., 0., 4., 4.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Detection stage'),
                                                       span(2, 0, 'Geometry stage', 'failed')))
    result.run_performance = NS(geometry=NS(status='failed'), cell=NS(status='skipped (no geometry)'))
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_geometry', geometry_error='failure'))
    tracker.succeeded(job)
    execution, = store.children(context.id)
    stages = {stage.name: stage for stage in store.children(execution.id)}
    detection = next(a for a in store.execution_output_artifacts(execution.id) if a.artifact_type == 'recognition_detection')
    assert detection in store.input_artifacts(stages['Geometry stage'].id)
    assert store.predecessors(stages['Geometry stage'].id) == (stages['Detection stage'],)
    assert stages['Cell stage'].status == Lifecycle.SKIPPED
    assert store.input_artifacts(stages['Cell stage'].id) == ()
    assert store.predecessors(stages['Cell stage'].id) == ()


def test_dependency_survives_detection_payload_failure(monkeypatch):
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('grid', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Detection stage'),
                                                       span(2, 0, 'Geometry stage', 'failed')))
    original = recorder.repository.record_result_payload
    def record(context_id, artifact_type, payload, *, producer_id):
        if artifact_type == 'recognition_detection':
            raise ValueError('detection snapshot unavailable')
        return original(context_id, artifact_type, payload, producer_id=producer_id)
    monkeypatch.setattr(recorder.repository, 'record_result_payload', record)
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_geometry', geometry_error='failure'))
    tracker.succeeded(job)
    execution, = store.children(context.id)
    detection, geometry = store.children(execution.id)
    assert store.predecessors(geometry.id) == (detection,)
    assert all(a.artifact_type != 'recognition_detection' for a in store.input_artifacts(geometry.id))
    assert any('detection snapshot unavailable' in line[2] for line in logs)


def test_input_failure_does_not_prevent_dependency(monkeypatch):
    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('grid', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Detection stage'),
                                                       span(2, 0, 'Geometry stage')))
    original = store.add_input
    def add_input(work_id, artifact_id):
        if store.get(artifact_id).artifact_type == 'recognition_detection':
            raise ValueError('input failed')
        return original(work_id, artifact_id)
    monkeypatch.setattr(store, 'add_input', add_input)
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_geometry'))
    tracker.succeeded(job)
    execution, = store.children(context.id)
    detection, geometry = store.children(execution.id)
    assert store.predecessors(geometry.id) == (detection,)
    assert any('input failed' in line[2] for line in logs)


def test_numeric_aggregate_preserves_identity_and_invalid_attribution():
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('timer', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Detection stage')))
    bad_index = numeric(12, 'first')
    bad_index.detection = Detection('mine_counter', .8, (0., 0., 1., 1.))
    second = numeric(0, 'second')
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_model', numeric_results={12: bad_index, 'unknown': second}))
    tracker.succeeded(job)
    execution, = store.children(context.id)
    artifacts = store.execution_output_artifacts(execution.id)
    aggregate = next(a for a in artifacts if a.artifact_type == 'recognition_numeric_aggregate')
    values = recorder.repository.payload(aggregate.id).results
    assert [(v.detection_index, v.detection_name, v.text) for v in values] == [(12, 'mine_counter', 'first'), (0, None, 'second')]
    assert any(a.artifact_type == 'recognition_detection' for a in artifacts)


def test_numeric_conflicting_detection_name_is_not_attributed():
    recorder, frame, context, tracker, _ = setup()
    store = recorder.repository.store
    job = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(job, frame)
    result = RecognitionResult([Detection('timer', .9, (0., 0., 2., 2.))])
    result.execution_trace = ExecutionTrace('trace', (span(0, None, 'Run All'),
        span(1, 0, 'Detection stage'), span(2, 0, 'Numeric recognition stage'),
        span(3, 2, 'timer (detection 1)')))
    value = numeric(0, '1')
    value.detection = Detection('mine_counter', .8, (0., 0., 1., 1.))
    tracker.record_result(1, 'all', CompleteRecognition(result, 'no_model', numeric_results={0: value}))
    execution, = store.children(context.id)
    artifacts = store.execution_output_artifacts(execution.id)
    assert any(a.artifact_type == 'recognition_numeric_aggregate' for a in artifacts)
    assert not any(a.artifact_type == 'recognition_numeric' for a in artifacts)


def test_run_all_multigrid_attempt_artifact_associations():
    from recognition_lab.recognition.pipeline import CellGridError, Settings
    from tests.integration.test_run_all_cells import setup_pipeline

    recorder, frame, context, tracker, logs = setup()
    store = recorder.repository.store
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    pipeline, _, _, result = setup_pipeline([True, True, True])
    prediction = board()
    from tests.support.cells import geometry
    result.grids = [geometry(i, prediction) for i in range(3)]
    for grid in result.grids:
        grid.compact_result.candidate_geometry.x_indices = (0, 3)
        grid.compact_result.candidate_geometry.y_indices = (0, 2)
    def recognize(image, result, grid):
        if grid.detection_index == 1:
            raise CellGridError('bad grid')
        return recognition(image, result, grid, prediction)
    pipeline.recognize_cells = recognize
    outcome = pipeline.run_all(frame.image, Settings(), pipeline.model_ids())
    tracker.record_result(1, 'all', outcome)
    tracker.succeeded(op)
    execution, = store.children(context.id)
    operations = {item.name: item for item in store.children(execution.id)}
    artifacts = store.execution_output_artifacts(execution.id)
    cells = [a for a in artifacts if a.artifact_type == 'recognition_cells']
    assert {recorder.repository.payload(a.id).detection_index for a in cells} == {0, 2}
    for artifact in cells:
        index = recorder.repository.payload(artifact.id).detection_index
        assert store.artifact_producer(artifact.id) == operations[f'Grid (detection {index + 1})']
    failed = operations['Grid (detection 2)']
    assert failed.status == Lifecycle.FAILED
    inputs = store.input_artifacts(failed.id)
    assert {a.artifact_type for a in inputs} == {'image', 'recognition_detection', 'recognition_geometry'}
    assert not logs


def test_cancelled_recognition_has_no_new_evidence():
    recorder, frame, context, tracker, logs = setup()
    op = NS(job=1, label='all recognition', history_configuration=lambda: {})
    tracker.started(op, frame)
    tracker.failed(op, 'interrupted', cancelled=True)
    execution, = recorder.repository.store.children(context.id)
    assert execution.status == Lifecycle.CANCELLED
    assert execution.outcome.code == 'worker_cancelled'
    link, = execution.recognition_results
    assert (link.role, link.disposition, link.source_id, link.artifact_ids) == ('default', 'unavailable', None, ())
    state = resolve_workflow_result(recorder.repository, execution, link)
    assert state.observations == state.artifacts == ()
    assert not logs


def test_rejected_geometry_links_candidate_evidence():
    recorder, frame, context, tracker, logs = setup()
    op = NS(job=1, label='geometry recognition', history_configuration=lambda: {})
    result = grids_result(board())
    compact = result.grids[0].compact_result
    compact.accepted = False
    compact.status = "rejected"
    candidate = compact.candidate_geometry
    candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
    tracker.started(op, frame)
    tracker.record_result(1, 'geometry', result)
    tracker.succeeded(op)
    execution, = recorder.repository.store.children(context.id)
    link, = execution.recognition_results
    assert execution.status == Lifecycle.COMPLETED and link.disposition == 'rejected'
    assert link.source_id == recorder.repository.store.initial_artifacts(context.id)[0].id
    artifact, = link.artifact_ids
    repository = recorder.repository
    assert repository.payload(artifact).grids[0].x_edges == tuple(candidate.x_edges)
    state = resolve_workflow_result(repository, execution, link)
    result = prepare_visualization(repository, visualization_key(repository, state, link.source_id))
    assert not result.detections
    grid, = result.grids
    assert grid.candidate_edges == (tuple(candidate.x_edges), tuple(candidate.y_edges))
    assert not grid.accepted
    assert not logs


def test_numeric_aggregate_requires_its_detection_and_yields_to_bound_individual():
    from recognition_lab.history.result_snapshots import (
        DetectionSnapshot, GridResultSnapshot, NumericResultSnapshot, NumericResultsSnapshot,
    )

    recorder, _, context, _, _ = setup()
    repo = recorder.repository
    store = repo.store
    image, *_ = store.initial_artifacts(context.id)
    earlier = store.create_execution(context.id, 'all recognition')
    execution = store.create_execution(context.id, 'all recognition')
    snapshot = GridResultSnapshot((
        DetectionSnapshot('timer', .9, (1, 1, 5, 5)),
        DetectionSnapshot('mine_counter', .8, (7, 1, 11, 5)),
    ), (), None, False)
    previous, current = [
        repo.record_result_payload(context.id, 'recognition_detection', snapshot, producer_id=owner.id)
        for owner in (earlier, execution)
    ]
    operation = store.create_operation(execution.id, 'Numeric recognition', category='numeric')
    store.add_input(operation.id, current.id)
    timer = NumericResultSnapshot(0, '12', (4, 4), (8, 8), (), (1, 1, 5, 5), False, 1, 'timer')
    counter = replace(timer, detection_index=1, text='06', detection_name='mine_counter')
    individual = repo.record_result_payload(context.id, 'recognition_numeric', timer, producer_id=operation.id)
    stale = repo.record_result_payload(
        context.id, 'recognition_numeric_aggregate',
        NumericResultsSnapshot((replace(counter, text='99'),), previous.id), producer_id=earlier.id)
    aggregate = repo.record_result_payload(
        context.id, 'recognition_numeric_aggregate',
        NumericResultsSnapshot((replace(timer, text='11'), counter), current.id), producer_id=execution.id)
    repo.link_result(execution.id, disposition='partial', source_id=image.id,
                     artifacts=(current.id, individual.id, stale.id, aggregate.id))
    link, = store.get(execution.id).recognition_results
    state = resolve_workflow_result(repo, execution, link)
    prepared = prepare_visualization(repo, visualization_key(repo, state, image.id))

    assert prepared.numeric_labels == ((0, '12'), (1, '06'))
    assert prepared.numeric_results == ((individual.id, timer), (aggregate.id, counter))
