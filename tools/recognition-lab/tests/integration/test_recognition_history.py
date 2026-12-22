import numpy as np
import pytest
from PIL import Image

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
from recognition_lab.execution.evidence import EvidenceOrigin, RecordingPolicy
from recognition_lab.recognition.results import CompleteRecognition, Detection, RecognitionResult
from tests.integration.test_capture_continuation import window
from tests.support.operations import deliver


def prepare(window, tmp_path):
    path = tmp_path / 'board.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    window.model_controls.device.setCurrentText('cpu')
    window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
    return window.history_recorder, window.history_recorder.current_context


def recognition_executions(store, context):
    acquisition, *executions = store.children(context.id)
    assert acquisition.name == 'Open Image'
    assert acquisition.status == Lifecycle.COMPLETED
    return tuple(executions)


def test_run_all_and_independent_repeated_actions(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    result = lambda: RecognitionResult([Detection('grid', .9, (1, 2, 10, 12))])
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(result(), 'no_model')
    window.pipeline.detect = lambda *args: result()
    store = recorder.repository.store
    image = store.initial_artifacts(context.id)[0]
    window.recognition_controller.run('all')
    running, = recognition_executions(store, context)
    assert running.status == Lifecycle.RUNNING and store.input_artifacts(running.id) == (image,)
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    assert store.get(running.id).status == Lifecycle.COMPLETED
    for _ in range(2):
        window.recognition_controller.run('yolo')
        deliver(app, window.operations)
    executions = recognition_executions(store, context)
    assert len(executions) == 3 and len({item.id for item in executions}) == 3
    assert all(item.status == Lifecycle.COMPLETED for item in executions)
    assert all(store.input_artifacts(item.id) == (image,) for item in executions)


def test_failure_and_obsolete_result_finish_history(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    def fail(*args):
        raise RuntimeError('inference failed')
    window.pipeline.detect = fail
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    failed, = recognition_executions(store, context)
    assert failed.status == Lifecycle.FAILED and failed.outcome.code == 'worker_failure'
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    window.set_frame(Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'replacement'))
    deliver(app, window.operations)
    assert recognition_executions(store, context)[1].status == Lifecycle.CANCELLED


def test_missing_context_rejected_request_and_recording_failure(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult()
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    window.recognition_controller.run('geometry')
    # Geometry without a grid is rejected before the worker is scheduled.
    assert recognition_executions(store, context) == ()
    monkeypatch.setattr(recorder, 'image_for_frame', lambda frame: (_ for _ in ()).throw(ValueError('storage failed')))
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    assert window.session.result is not None and recognition_executions(store, context) == ()
    assert 'Recognition recording failed' in window.session_log.text()
    recorder.repository.clear()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    assert recorder.current_context is None
    assert store.children(recorder.repository.session.id) == ()


def test_continued_frame_becomes_execution_input(app, window, tmp_path, monkeypatch):
    from tests.integration.test_capture_continuation import initialized

    recorder, context = prepare(window, tmp_path)
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    initialized(window)
    frame = Frame(np.full((20, 32, 3), 42, dtype=np.uint8), None, 'continued')
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    window.capture(False, continuation=True)
    assert window.session.frame is frame
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    store = recorder.repository.store
    execution, = recognition_executions(store, context)
    image, = store.input_artifacts(execution.id)
    assert image.id != store.initial_artifacts(context.id)[0].id
    assert image.producer_id is None
    assert np.array_equal(recorder.repository.payload(image.id), frame.image)


def test_failed_association_cancels_pending_record_without_affecting_live_result(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    monkeypatch.setattr(store, 'add_input', lambda *args: (_ for _ in ()).throw(ValueError('association failed')))
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.CANCELLED
    assert execution.outcome.code == 'recording_failed'
    assert window.session.result is not None


def test_terminal_transition_retries_preserve_success_and_failure(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    original = store.transition
    attempts = []
    def flaky(identity, status, *, outcome=None):
        if status in (Lifecycle.COMPLETED, Lifecycle.FAILED):
            attempts.append((identity, status, outcome))
            if sum(item[0] == identity for item in attempts) == 1:
                raise ValueError('temporary failure')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', flaky)
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    def fail(*args):
        raise RuntimeError('inference failed')
    window.pipeline.detect = fail
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    success, failure = recognition_executions(store, context)
    assert success.status == Lifecycle.COMPLETED
    assert failure.status == Lifecycle.FAILED
    assert failure.outcome.code == 'worker_failure' and failure.outcome.detail == 'RuntimeError: inference failed'
    assert [item[1] for item in attempts] == [Lifecycle.COMPLETED, Lifecycle.COMPLETED, Lifecycle.FAILED, Lifecycle.FAILED]
    assert attempts[2][2] == attempts[3][2]


def test_persistent_failure_then_later_job_preserves_intended_status(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    original = store.transition
    blocked = set()
    def flaky(identity, status, *, outcome=None):
        if status == Lifecycle.COMPLETED and (not blocked or identity in blocked):
            blocked.add(identity)
            raise ValueError('persistent failure')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', flaky)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    assert first.status == Lifecycle.RUNNING and window.session.result is not None
    assert 'persistent failure' in window.session_log.text()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, second = recognition_executions(store, context)
    assert first.status == Lifecycle.RUNNING and second.status == Lifecycle.COMPLETED
    blocked.clear()
    monkeypatch.setattr(store, 'transition', original)
    window.recognition_history.finished()
    assert store.get(first.id).status == Lifecycle.COMPLETED


def test_failed_registration_cleanup_is_retained_and_retried(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    original = store.transition
    cancelled = []
    def transition(identity, status, *, outcome=None):
        if status == Lifecycle.CANCELLED:
            cancelled.append((identity, outcome))
            if len(cancelled) == 1:
                raise ValueError('cleanup temporarily failed')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', transition)
    monkeypatch.setattr(store, 'add_input', lambda *args: (_ for _ in ()).throw(ValueError('association failed')))
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.CANCELLED and execution.outcome.code == 'recording_failed'
    assert len(cancelled) == 2 and cancelled[0][1] == cancelled[1][1]
    assert window.session.result is not None


def test_effective_configuration_snapshots_for_run_all_and_repeated_detection(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.model_controls.conf.setValue(.31)
    window.model_controls.imgsz.setValue(640)
    window.model_controls.padding.setValue(11)
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(RecognitionResult(), 'no_model')
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('all')
    all_run, = recognition_executions(store, context)
    config = all_run.configuration.values
    assert config['workflow'] == 'all'
    assert config['models']['yolo']['id'] == 1
    assert config['detection']['confidence'] == .31
    assert config['detection']['image_size'] == 640
    assert config['geometry']['padding'] == 11
    assert config['detection']['device'] == 'cpu'
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    window.model_controls.conf.setValue(.52)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    window.model_controls.conf.setValue(.76)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    _, first, second = recognition_executions(store, context)
    assert first.configuration.values['detection']['confidence'] == .52
    assert second.configuration.values['detection']['confidence'] == .76
    assert 'geometry' not in first.configuration.values
    window.pipeline.yolo_id = 99
    assert config['models']['yolo']['id'] == 1 and config['detection']['confidence'] == .31


def test_configuration_failure_does_not_record_misleading_execution(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult()
    def fail(*args, **kwargs):
        raise ValueError('configuration unavailable')
    monkeypatch.setattr(window.recognition_controller, '_history_configuration', fail)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    assert recognition_executions(store, context) == ()
    assert window.session.result is not None
    assert 'configuration unavailable' in window.session_log.text()


def test_stage_specific_configuration_values(window, tmp_path):
    from types import SimpleNamespace
    from recognition_lab.execution import ConfigurationSnapshot
    from recognition_lab.recognition.pipeline import Settings

    prepare(window, tmp_path)
    controller = window.recognition_controller
    settings = Settings(device='cpu', padding=5, batch_size=3, inference_policy='full_tiles')
    geometry = controller._history_configuration('geometry', settings=settings)
    assert geometry['geometry']['padding'] == 5 and geometry['geometry']['batch_size'] == 3
    assert 'detection' not in geometry
    policy = SimpleNamespace(mode='bucketed', buckets=(16, 32))
    request = SimpleNamespace(cells=((1, 2),))
    cell = ConfigurationSnapshot(controller._history_configuration('cell', request=request, incremental=True, batch_policy=policy))
    assert cell.values['cell']['cells'] == ((1, 2),)
    assert cell.values['cell']['batch_policy']['buckets'] == (16, 32)
    numeric = controller._history_configuration('numeric', index=2)
    assert numeric['numeric']['detection_index'] == 2
    dense_request = SimpleNamespace(provenance=SimpleNamespace(resolved_device='cpu', model_id=4),
                                    identity=SimpleNamespace(kind='trial', index=1, subindex=3))
    dense = controller._history_configuration('dense', request=dense_request)
    assert dense['dense']['device'] == 'cpu' and dense['dense']['selection_subindex'] == 3


def test_detection_geometry_and_run_all_register_only_new_outputs(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    result = RecognitionResult([Detection('grid', .9, (1, 2, 10, 12))])
    window.pipeline.detect = lambda *args: result
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    image, = store.input_artifacts(first.id)
    artifact, = store.output_artifacts(first.id)
    assert store.artifact_producer(artifact.id) == first
    assert artifact.artifact_type == 'recognition_detection'
    result.detections[0].confidence = .1
    assert recorder.repository.payload(artifact.id).detections[0].confidence == .9
    window.pipeline.phase = object()
    window.pipeline.geometry = lambda image, previous, settings: RecognitionResult(list(previous.detections))
    window.recognition_controller.run('geometry')
    deliver(app, window.operations)
    geometry = recognition_executions(store, context)[1]
    geometry_ref, = store.output_artifacts(geometry.id)
    value = recorder.repository.payload(geometry_ref.id)
    assert value.detections_reused and value.detections == ()
    assert store.input_artifacts(geometry.id) == (image, artifact)
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(RecognitionResult([Detection('grid', .8, (1, 2, 5, 6))]), 'no_model')
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    run = recognition_executions(store, context)[2]
    output, = store.output_artifacts(run.id)
    assert output.id != artifact.id and store.artifact_producer(output.id) == run
    assert not recorder.repository.payload(output.id).detections_reused


def test_live_artifact_associations_follow_accepted_results(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    history = window.recognition_history
    window.pipeline.detect = lambda *args: RecognitionResult([Detection('grid', .9, (1, 2, 10, 12))])

    def run(mode):
        window.recognition_controller.run(mode)
        deliver(app, window.operations)

    run('yolo')
    first = history.live_artifact('detection')
    assert first == store.output_artifacts(recognition_executions(store, context)[-1].id)[0]
    run('yolo')
    second = history.live_artifact('detection')
    assert second != first
    assert recorder.repository.payload(first.id) == recorder.repository.payload(second.id)

    window.pipeline.phase = object()
    window.pipeline.geometry = lambda image, previous, settings: RecognitionResult(list(previous.detections))
    run('geometry')
    geometry = history.live_artifact('geometry')
    assert geometry == store.output_artifacts(recognition_executions(store, context)[-1].id)[0]
    assert history.live_artifact('detection') == second
    run('geometry')
    assert history.live_artifact('geometry') != geometry
    assert history.live_artifact('detection') == second

    original = store.create_artifact
    def fail_geometry(context_id, artifact_type, **kwargs):
        if artifact_type == 'recognition_geometry':
            raise ValueError('registration failed')
        return original(context_id, artifact_type, **kwargs)
    monkeypatch.setattr(store, 'create_artifact', fail_geometry)
    run('geometry')
    assert history.live_artifact('geometry') is None

    assert history.live_artifact('detection') == second

    def fail(context_id, artifact_type, **kwargs):
        if artifact_type == 'recognition_detection':
            raise ValueError('registration failed')
        return original(context_id, artifact_type, **kwargs)
    monkeypatch.setattr(store, 'create_artifact', fail)
    run('yolo')
    assert history.live_artifact('detection') is None
    assert history.live_artifact('geometry') is None
    monkeypatch.setattr(store, 'create_artifact', original)
    run('yolo')
    assert history.live_artifact('detection') is not None
    window.recognition_controller.models_unloaded()
    assert history.live_artifact('detection') is None
    run('yolo')
    assert history.live_artifact('detection') is not None
    recorder.repository.clear()
    assert history.live_artifact('detection') is None
    assert history.live_artifact('geometry') is None


def test_cross_execution_geometry_and_full_cell_reuse(app, window, tmp_path, monkeypatch):
    from dataclasses import replace
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    from tests.support.cells import board, grids_result, recognition

    recorder, context = prepare(window, tmp_path)
    store, history = recorder.repository.store, window.recognition_history
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    window.recognition_controller.snapshot_changed = lambda: None
    window.recognition_controller.derived_changed = lambda: None
    window.recognition_controller.status_changed = lambda: None
    prediction = board()
    result = grids_result(prediction)
    def add_indices(value):
        candidate = value.grids[0].compact_result.candidate_geometry
        candidate.x_indices = tuple(range(len(candidate.x_edges)))
        candidate.y_indices = tuple(range(len(candidate.y_edges)))
        return value
    add_indices(result)
    def span(i, parent, name, start, end):
        return TraceSpan(i, parent, name, start, end, 1, 'worker', 'completed')
    result.execution_trace = ExecutionTrace('all', (span(0, None, 'Run All', 1, 100),
        span(1, 0, 'Detection stage', 2, 40), span(2, 0, 'Geometry stage', 41, 90)))
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(result, 'no_model')
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    all_execution, = recognition_executions(store, context)
    detection = history.live_artifact('detection')
    original_geometry = history.live_artifact('geometry')
    detection_producer = store.artifact_producer(detection.id)
    assert detection_producer.category == 'detection'

    geometry_trace = ExecutionTrace('geometry', (span(0, None, 'Geometry API', 1, 10),))
    def compute_geometry(image, previous, settings):
        return replace(add_indices(grids_result(prediction)), detections=list(previous.detections),
                       detection_provenance=previous.detection_provenance, execution_trace=geometry_trace)
    window.pipeline.geometry = compute_geometry
    window.recognition_controller.run('geometry')
    geometry_execution = recognition_executions(store, context)[1]
    assert detection in store.input_artifacts(geometry_execution.id)
    # The recorded request remains authoritative even if the live association changes before delivery.
    original_lookup = history.live_artifact
    monkeypatch.setattr(history, 'live_artifact', lambda kind: None)
    deliver(app, window.operations)
    monkeypatch.setattr(history, 'live_artifact', original_lookup)
    geometry_op, = store.children(geometry_execution.id)
    assert detection in store.input_artifacts(geometry_op.id)
    assert store.predecessors(geometry_op.id) == (detection_producer,)
    replacement = history.live_artifact('geometry')
    assert replacement != original_geometry and store.artifact_producer(replacement.id) == geometry_op
    assert len([a for a in store.execution_output_artifacts(geometry_execution.id)
                if a.artifact_type == 'recognition_geometry']) == 1

    selection = window.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    cell_trace = ExecutionTrace('cell', (span(0, None, 'Cell recognition API', 1, 10),))
    window.pipeline.recognize_cells = lambda image, source, grid: replace(
        recognition(image, source, grid, prediction), execution_trace=cell_trace)
    window.recognition_controller.run_cells()
    cell_execution = recognition_executions(store, context)[2]
    assert set(store.input_artifacts(cell_execution.id)) == {store.initial_artifacts(context.id)[0], detection, replacement}
    transition = store.transition
    failed = []
    def retry_terminal(identity, status, **kwargs):
        if identity == cell_execution.id and status == Lifecycle.COMPLETED and not failed:
            failed.append(identity)
            raise ValueError('temporary terminal failure')
        return transition(identity, status, **kwargs)
    monkeypatch.setattr(store, 'transition', retry_terminal)
    deliver(app, window.operations)
    monkeypatch.setattr(store, 'transition', transition)
    cell_op, = store.children(cell_execution.id)
    assert set(store.input_artifacts(cell_op.id)) == {store.initial_artifacts(context.id)[0], detection, replacement}
    assert set(store.predecessors(cell_op.id)) == {detection_producer, geometry_op}
    assert original_geometry not in store.input_artifacts(cell_execution.id)
    assert [a.artifact_type for a in store.execution_output_artifacts(cell_execution.id)].count('recognition_cells') == 1
    assert failed and store.get(cell_execution.id).status == Lifecycle.COMPLETED

    panel = window.history_panel
    for record, expected in ((context, (0, 0, 0)), (detection_producer, (2, 0, 0)),
                             (geometry_op, (2, 1, 0)), (cell_op, (2, 1, 1)),
                             (cell_execution, (2, 1, 1))):
        assert panel.select_record(record.id)
        prepared = window.history_viewer.prepared
        assert tuple(map(len, (prepared.detections, prepared.grids, prepared.boards))) == expected
    panel.return_to_live()

    # A missing detection association must not hide the available geometry.
    monkeypatch.setattr(history, 'live_artifact', lambda kind: None if kind == 'detection' else original_lookup(kind))
    window.recognition_controller.run_cells()
    missing_execution = recognition_executions(store, context)[3]
    deliver(app, window.operations)
    missing_op, = store.children(missing_execution.id)
    assert replacement in store.input_artifacts(missing_execution.id)
    assert detection not in store.input_artifacts(missing_execution.id)
    assert replacement in store.input_artifacts(missing_op.id)
    assert store.predecessors(missing_op.id) == (geometry_op,)
    assert store.get(missing_execution.id).status == Lifecycle.COMPLETED


def test_reused_input_failure_does_not_block_other_history_or_recognition(app, window, tmp_path, monkeypatch):
    from dataclasses import replace
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    from tests.support.cells import board, grids_result, recognition

    recorder, context = prepare(window, tmp_path)
    store, history = recorder.repository.store, window.recognition_history
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    window.recognition_controller.snapshot_changed = lambda: None
    window.recognition_controller.derived_changed = lambda: None
    window.recognition_controller.status_changed = lambda: None
    prediction = board()
    result = grids_result(prediction)
    candidate = result.grids[0].compact_result.candidate_geometry
    candidate.x_indices, candidate.y_indices = (0, 1, 2, 3), (0, 1, 2)
    # No measured stages: both artifacts are produced by the Run All execution.
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(result, 'no_model')
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    producer, = recognition_executions(store, context)
    detection, geometry = history.live_artifact('detection'), history.live_artifact('geometry')
    assert store.artifact_producer(detection.id) == store.artifact_producer(geometry.id) == producer
    selection = window.session.selection
    selection.select(selection.snapshot.geometry_id(0))
    trace = ExecutionTrace('cell', (TraceSpan(0, None, 'Cell recognition API', 1, 10, 1, 'worker', 'completed'),))
    window.pipeline.recognize_cells = lambda image, source, grid: replace(
        recognition(image, source, grid, prediction), execution_trace=trace)
    original = store.add_input
    def add_input(work_id, artifact_id):
        if artifact_id == detection.id:
            raise ValueError('input registration failed')
        return original(work_id, artifact_id)
    monkeypatch.setattr(store, 'add_input', add_input)
    window.recognition_controller.run_cells()
    deliver(app, window.operations)
    execution = recognition_executions(store, context)[1]
    operation, = store.children(execution.id)
    assert geometry in store.input_artifacts(execution.id)
    assert geometry in store.input_artifacts(operation.id)
    assert store.predecessors(operation.id) == (producer,)
    assert store.get(execution.id).status == Lifecycle.COMPLETED
    assert selection.cell_result is not None
    assert 'input registration failed' in window.session_log.text()


def test_snapshot_failure_and_terminal_retry_do_not_change_live_result_or_duplicate(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    result = RecognitionResult([Detection('grid', .7, (1, 2, 3, 4))])
    window.pipeline.detect = lambda *args: result
    import recognition_lab.history.recognition as history
    original = history.grid_result_snapshot
    monkeypatch.setattr(history, 'grid_result_snapshot', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('snapshot failed')))
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    assert first.status == Lifecycle.COMPLETED and store.output_artifacts(first.id) == ()
    assert window.session.result is result and 'snapshot failed' in window.session_log.text()
    monkeypatch.setattr(history, 'grid_result_snapshot', original)
    transition = store.transition
    attempts = []
    def retry(identity, status, *, outcome=None):
        if status == Lifecycle.COMPLETED and not attempts:
            attempts.append(identity)
            raise ValueError('temporary terminal failure')
        return transition(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', retry)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    second = recognition_executions(store, context)[1]
    assert second.status == Lifecycle.COMPLETED and len(store.output_artifacts(second.id)) == 1


def test_obsolete_result_has_no_output(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    window.set_frame(Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'replacement'))
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.CANCELLED and store.output_artifacts(execution.id) == ()


def test_run_all_multiple_outputs_and_partial_failure(app, window, tmp_path):
    from types import SimpleNamespace
    from recognition_lab.recognition.results import Crop, NumericRecognition
    from tests.support.cells import board, grids_result, recognition

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    image = window.session.frame.image
    def run_all(*args, **kwargs):
        prediction = board()
        result = grids_result(prediction)
        candidate = result.grids[0].compact_result.candidate_geometry
        candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
        cell = recognition(image, result, result.grids[0], prediction)
        result.detections.append(Detection('timer', .8, (2, 2, 5, 6)))
        inference = SimpleNamespace(text='42', original_size=(8, 8), input_size=(16, 16), frame_path=(4, 2))
        numeric = NumericRecognition(inference, image, result, 1, result.detections[1], Crop((0, 12, 8, 16), False),
                                     None, 4, 'numeric.pt', None, 'unavailable', 'cpu', 1.)
        return CompleteRecognition(result, 'completed', cell_results={cell.grid.detection_index: cell}, numeric_results={1: numeric},
                                   numeric_errors={2: ('partial numeric failure', 'detail')}, numeric_status='completed')
    window.pipeline.run_all = run_all
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    artifacts = store.output_artifacts(execution.id)
    assert [item.artifact_type for item in artifacts] == ['recognition_detection', 'recognition_geometry', 'recognition_cells', 'recognition_numeric_aggregate']
    assert all(store.artifact_producer(item.id) == execution for item in artifacts)
    assert recorder.repository.payload(artifacts[3].id).results[0].text == '42'
    assert execution.status == Lifecycle.COMPLETED


def test_result_registration_failure_preserves_live_and_has_no_orphan(app, window, tmp_path, monkeypatch):
    import recognition_lab.history.repository as repository_module
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult([Detection('grid', .9, (1, 2, 5, 6))])
    def fail(value):
        raise ValueError('payload preparation failed')
    monkeypatch.setattr(repository_module, '_validate_payload', fail)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.COMPLETED
    assert store.output_artifacts(execution.id) == ()
    assert window.session.result is not None
    assert 'payload preparation failed' in window.session_log.text()


def test_result_reference_creation_failure_preserves_live_result(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult([Detection('grid', .9, (1, 2, 5, 6))])
    original = store.create_artifact
    def create(context_id, artifact_type, **kwargs):
        if artifact_type == 'recognition_detection':
            raise ValueError('artifact creation failed')
        return original(context_id, artifact_type, **kwargs)
    monkeypatch.setattr(store, 'create_artifact', create)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.COMPLETED and store.output_artifacts(execution.id) == ()
    assert window.session.result is not None
    assert 'artifact creation failed' in window.session_log.text()


def setup_dense(window, tmp_path):
    from pathlib import Path
    from recognition_lab.models.identity import ModelIdentity
    from recognition_lab.recognition.provenance import GeometryProvenance
    from tests.support.observations import example, nodes

    recorder, context = prepare(window, tmp_path)
    result, _, _ = example()
    result.geometry_provenance = GeometryProvenance('auto', 'cpu', '/model/phase.pt', 7, 0, 8, 'abc', 'available')
    window.pipeline.phase, window.pipeline.phase_id = object(), 7
    window.pipeline.phase_path = Path('/model/phase.pt')
    window.pipeline.phase_identity = ModelIdentity('abc', 'available')
    state = window.session.selection
    state.replace(result)
    state.select(nodes(state.snapshot)['preliminary'].children[0].id)
    return recorder, context


@pytest.mark.parametrize('policy', tuple(RecordingPolicy))
def test_dense_accepted_delivery_records_independent_values(app, window, tmp_path, monkeypatch, policy):
    import recognition_lab.recognition.controller as controller_module
    from recognition_lab.inspection.dense_inspection import DensePrediction

    recorder, context = setup_dense(window, tmp_path)
    fields = np.arange(9 * 40 * 40, dtype=np.float32).reshape(9, 40, 40)
    calls = []

    def predict(pipeline, request):
        calls.append(request)
        return DensePrediction(request, fields, 12.5)

    window.configuration_dialog.evidence_policy.setCurrentIndex(
        window.configuration_dialog.evidence_policy.findData(policy.value))
    monkeypatch.setattr(controller_module, 'predict_dense', predict)
    window.recognition_controller.run_dense_inspection()
    deliver(app, window.operations)
    store = recorder.repository.store
    execution, = recognition_executions(store, context)
    output, = store.output_artifacts(execution.id)
    value = recorder.repository.payload(output.id)
    assert execution.status == Lifecycle.COMPLETED and output.artifact_type == 'dense_inspection'
    assert store.artifact_producer(output.id) == execution
    assert store.input_artifacts(execution.id) == (store.initial_artifacts(context.id)[0],)
    assert execution.configuration.values['dense']['device'] == 'cpu'
    assert execution.recognition_evidence_policy is policy
    assert len(calls) == 1
    assert value.origin is EvidenceOrigin.DIAGNOSTIC_REINFERENCE
    assert value.shape == (9, 40, 40) and value.selection_kind == 'trial'
    np.testing.assert_array_equal(value.fields(), fields)
    assert value.known_mask().shape == (40, 40)
    fields[:] = 0
    assert value.fields()[1, 0, 0] == 1600
    recovered = value.fields()
    recovered[:] = 0
    assert recorder.repository.payload(output.id).fields()[1, 0, 0] == 1600


def test_dense_failure_and_obsolete_delivery_are_isolated(app, window, tmp_path, monkeypatch):
    import recognition_lab.recognition.controller as controller_module
    import recognition_lab.history.recognition as history_module
    from recognition_lab.inspection.dense_inspection import DensePrediction

    recorder, context = setup_dense(window, tmp_path)
    fields = np.ones((9, 40, 40), dtype=np.float32)
    monkeypatch.setattr(controller_module, 'predict_dense', lambda pipeline, request: DensePrediction(request, fields, 2.))
    monkeypatch.setattr(history_module, 'dense_inspection_snapshot', lambda value: (_ for _ in ()).throw(ValueError('dense snapshot failed')))
    window.recognition_controller.run_dense_inspection()
    deliver(app, window.operations)
    store = recorder.repository.store
    first, = recognition_executions(store, context)
    assert first.status == Lifecycle.COMPLETED and store.output_artifacts(first.id) == ()
    assert window.session.selection.dense_prediction is not None
    assert 'dense snapshot failed' in window.session_log.text()
    attempts = []
    def track(value):
        attempts.append(value)
        raise ValueError('obsolete snapshot unexpectedly attempted')
    monkeypatch.setattr(history_module, 'dense_inspection_snapshot', track)
    window.recognition_controller.run_dense_inspection()
    window.session.selection.select(None)
    deliver(app, window.operations)
    second = recognition_executions(store, context)[1]
    assert store.output_artifacts(second.id) == () and attempts == []


def test_independent_and_incremental_cell_delivery(app, window, tmp_path):
    from dataclasses import replace
    from types import SimpleNamespace
    from cell_recognition.incremental import IncrementalWorkload
    from tests.support.cells import board, grids_result, recognition

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    prediction = board()
    result = grids_result(prediction)
    selection = window.session.selection
    selection.replace(result)
    selection.select(selection.snapshot.geometry_id(0))
    live_session = SimpleNamespace(loaded_model=window.pipeline.cell)
    def recognize(image, source, grid, **options):
        if options.get('cells') is not None:
            prediction.incremental_workload = IncrementalWorkload(6, (0, 1), (1,))
        return replace(recognition(image, source, grid, prediction), incremental_session=live_session)
    window.pipeline.recognize_cells = recognize
    window.recognition_controller.run_cells()
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    first_ref, = store.output_artifacts(first.id)
    assert first.status == Lifecycle.COMPLETED and first_ref.artifact_type == 'recognition_cells'
    assert not first.configuration.values['cell']['incremental']
    assert store.artifact_producer(first_ref.id) == first
    assert store.input_artifacts(first.id) == (store.initial_artifacts(context.id)[0],)
    original = recorder.repository.payload(first_ref.id).predictions
    prediction.visible_predictions[:] = 5
    assert recorder.repository.payload(first_ref.id).predictions == original
    selection.select_refresh_cell(0, 0)
    window.recognition_controller.run_incremental_cells()
    deliver(app, window.operations)
    second = recognition_executions(store, context)[1]
    second_ref, = store.output_artifacts(second.id)
    payload = recorder.repository.payload(second_ref.id)
    assert second.status == Lifecycle.COMPLETED and second.configuration.values['cell']['incremental']
    assert payload.scope == 'incremental' and payload.requested_indices == (0, 1) and payload.encoded_indices == (1,)


def test_independent_numeric_delivery(app, window, tmp_path):
    from types import SimpleNamespace
    from recognition_lab.recognition.results import Crop, NumericRecognition
    from tests.support.cells import board, grids_result

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    result = grids_result(board())
    selection = window.session.selection
    selection.replace(result)
    selection.select(selection.snapshot.detection_id(1))
    inference = SimpleNamespace(text='42', original_size=(8, 8), input_size=(16, 16), frame_path=(4, 2), input_image=Image.new('RGB', (16, 16)))
    def recognize(image, source, index):
        return NumericRecognition(inference, image, source, index, source.detections[index],
                                  Crop((0, 12, 8, 16), False), Image.new('RGB', (8, 8)), 4, 'numeric.pt', None, 'unavailable', 'cpu', 1.)
    window.pipeline.recognize_numeric = recognize
    window.recognition_controller.derived_changed = lambda: None
    window.recognition_controller.run_numeric()
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    output, = store.output_artifacts(execution.id)
    assert execution.status == Lifecycle.COMPLETED and output.artifact_type == 'recognition_numeric'
    assert execution.configuration.values['numeric']['detection_index'] == 1
    assert store.artifact_producer(output.id) == execution
    assert store.input_artifacts(execution.id) == (store.initial_artifacts(context.id)[0],)
    inference.text = '99'
    assert recorder.repository.payload(output.id).text == '42'


def test_dense_terminal_retry_does_not_duplicate_artifact(app, window, tmp_path, monkeypatch):
    import recognition_lab.recognition.controller as controller_module
    from recognition_lab.inspection.dense_inspection import DensePrediction

    recorder, context = setup_dense(window, tmp_path)
    store = recorder.repository.store
    monkeypatch.setattr(controller_module, 'predict_dense', lambda pipeline, request: DensePrediction(request, np.zeros((9, 40, 40), dtype=np.float32), 1.))
    original = store.transition
    calls = []
    def transition(identity, status, *, outcome=None):
        if status == Lifecycle.COMPLETED and not calls:
            calls.append(identity)
            raise ValueError('temporary transition failure')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', transition)
    window.recognition_controller.run_dense_inspection()
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    assert execution.status == Lifecycle.COMPLETED
    assert len(store.output_artifacts(execution.id)) == 1


def test_recorded_trace_stages_outcomes_and_terminal_retry(app, window, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    def span(identity, parent, name, start, end, status='completed', thread=17):
        return TraceSpan(identity, parent, name, start, end, thread, 'worker', status,
                         'RuntimeError' if status == 'failed' else None)
    trace = ExecutionTrace('measured', (
        span(0, None, 'Run All', 100, 900),
        span(1, 0, 'Detection stage', 110, 300),
        span(2, 1, 'Detection API', 120, 290),
        span(3, 0, 'Geometry stage', 310, 500, 'failed'),
        span(4, 0, 'Numeric recognition stage', 510, 850),
        span(5, 4, 'timer (detection 1)', 520, 650),
        span(6, 4, 'timer (detection 2)', 660, 800, 'failed'),
    ))
    result = RecognitionResult()
    result.execution_trace = trace
    result.run_performance = SimpleNamespace(geometry=SimpleNamespace(status='failed'),
                                              numeric=SimpleNamespace(status='failed'),
                                              cell=SimpleNamespace(status='skipped (no model)'))
    window.recognition_controller.snapshot_changed = lambda: None
    window.recognition_controller.derived_changed = lambda: None
    window.recognition_controller.status_changed = lambda: None
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(result, 'no_model')
    original = store.transition
    failures = []
    def transition(identity, status, *, outcome=None):
        if status == Lifecycle.COMPLETED and identity == recognition_executions(store, context)[0].id and not failures:
            failures.append(identity)
            raise ValueError('temporary failure')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', transition)
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    execution, = recognition_executions(store, context)
    operations = store.children(execution.id)
    assert [(value.category, value.status) for value in operations] == [
        ('detection', Lifecycle.COMPLETED), ('geometry', Lifecycle.FAILED),
        ('numeric', Lifecycle.COMPLETED), ('numeric', Lifecycle.FAILED), ('cell', Lifecycle.SKIPPED)]
    detection = operations[0]
    assert detection.execution_id == execution.id
    timing = detection.occurrence
    assert (timing.occurrence.start_ns, timing.occurrence.end_ns, timing.occurrence.span_id) == (110, 300, 1)
    assert timing.occurrence.parent_span_id == 0 and timing.occurrence.thread_id == 17
    assert timing.recorded_ns != timing.occurrence.start_ns
    assert operations[-1].occurrence is None
    outputs = store.output_artifacts(execution.id)
    assert [item.artifact_type for item in outputs].count('recognition_trace') == 1
    retained = recorder.repository.payload(next(item.id for item in outputs if item.artifact_type == 'recognition_trace'))
    assert retained == trace and retained is not trace
    assert all(store.artifact_producer(item.id) == execution for item in outputs)
    assert execution.status == Lifecycle.COMPLETED


def test_independent_trace_recording_and_missing_evidence(app, window, tmp_path):
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    trace = ExecutionTrace('detection', (TraceSpan(0, None, 'Detection API', 5, 19, 23, 'worker', 'completed'),))
    window.pipeline.detect = lambda *args: RecognitionResult(execution_trace=trace)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, = recognition_executions(store, context)
    op, = store.children(first.id)
    assert op.category == 'detection' and op.occurrence.occurrence.duration_ns == 14
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    second = recognition_executions(store, context)[1]
    assert store.children(second.id) == ()
    assert [a.artifact_type for a in store.output_artifacts(second.id)] == ['recognition_detection']

    panel = window.history_panel
    acquisition = store.children(context.id)[0]
    assert panel.select_record(acquisition.id)
    performance = window.performance_panel
    timeline = window.diagnostics_panel.timeline
    assert len(performance._traces) == 2
    assert timeline.selected_identity[0].startswith('lifecycle:')
    assert panel.select_record(op.id)
    assert timeline.canvas.trace.root.duration_ms == 14 / 1e6
    assert len(timeline.canvas.trace.spans) == 1
    assert window.history_timeline.span_records[timeline.selected_identity] == op.id
    assert panel.select_record(second.id)
    assert len(performance._traces) == 1
    assert recognition_executions(store, context) == (first, second)
    panel.return_to_live()


def test_trace_registration_failure_does_not_block_execution(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    trace = ExecutionTrace('detection', (TraceSpan(0, None, 'Detection API', 5, 19, 23, 'worker', 'completed'),))
    window.pipeline.detect = lambda *args: RecognitionResult(execution_trace=trace)
    def fail(*args, **kwargs):
        raise ValueError('occurrence storage failed')
    monkeypatch.setattr(store, 'record_operation_occurrence', fail)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    operation, = store.children(execution.id)
    assert execution.status == Lifecycle.COMPLETED and operation.status == Lifecycle.COMPLETED
    assert operation.occurrence is None
    assert window.session.result is not None
    assert 'occurrence storage failed' in window.session_log.text()


def test_stage_terminal_failure_retries_before_parent_completion(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    trace = ExecutionTrace('stage-retry', (TraceSpan(0, None, 'Detection API', 5, 19, 23, 'worker', 'completed'),))
    window.pipeline.detect = lambda *args: RecognitionResult(execution_trace=trace)
    original = store.transition
    attempts = []
    def flaky(identity, status, *, outcome=None):
        if status == Lifecycle.COMPLETED and identity != recognition_executions(store, context)[0].id and len(attempts) < 2:
            attempts.append(identity)
            raise ValueError('stage transition failed')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', flaky)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    operation, = store.children(execution.id)
    assert operation.status == Lifecycle.COMPLETED and execution.status == Lifecycle.COMPLETED
    assert len(attempts) == 2
    assert len([a for a in store.output_artifacts(execution.id) if a.artifact_type == 'recognition_trace']) == 1


def test_failed_stage_with_timing_failure_retains_failure(app, window, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    trace = ExecutionTrace('trace', (TraceSpan(0, None, 'Run All', 1, 10, 3, 'worker', 'completed'),
                                     TraceSpan(1, 0, 'Geometry stage', 2, 8, 3, 'worker', 'failed', 'RuntimeError')))
    result = RecognitionResult(execution_trace=trace)
    result.run_performance = SimpleNamespace(geometry=SimpleNamespace(status='failed'))
    window.recognition_controller.snapshot_changed = lambda: None
    window.recognition_controller.derived_changed = lambda: None
    previous_cell_id = window.pipeline.cell_id
    window.pipeline.cell_id = None
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(result, 'no_model', geometry_error='failed')
    monkeypatch.setattr(store, 'record_operation_occurrence', lambda *args, **kwargs: (_ for _ in ()).throw(ValueError('timing failure')))
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    window.pipeline.cell_id = previous_cell_id
    execution, = recognition_executions(store, context)
    operation, = store.children(execution.id)
    assert operation.status == Lifecycle.FAILED and operation.occurrence is None
    assert execution.status == Lifecycle.COMPLETED and 'timing failure' in window.session_log.text()


def test_trace_payload_failure_preserves_operation_outcome(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    recorder, context = prepare(window, tmp_path)
    repository, store = recorder.repository, recorder.repository.store
    trace = ExecutionTrace('trace', (TraceSpan(0, None, 'Detection API', 1, 10, 3, 'worker', 'completed'),))
    window.pipeline.detect = lambda *args: RecognitionResult(execution_trace=trace)
    original = repository.record_result_payload
    def save(context_id, artifact_type, payload, *, producer_id):
        if artifact_type == 'recognition_trace':
            raise ValueError('trace storage failed')
        return original(context_id, artifact_type, payload, producer_id=producer_id)
    monkeypatch.setattr(repository, 'record_result_payload', save)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    operation, = store.children(execution.id)
    assert operation.status == Lifecycle.COMPLETED and operation.occurrence is not None
    assert execution.status == Lifecycle.COMPLETED and window.session.result is not None
    assert 'trace storage failed' in window.session_log.text()
    assert [a.artifact_type for a in store.execution_output_artifacts(execution.id)] == ['recognition_detection']


def test_stage_start_transition_retry_preserves_actual_outcome(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    trace = ExecutionTrace('trace', (TraceSpan(0, None, 'Detection API', 1, 10, 3, 'worker', 'completed'),))
    window.pipeline.detect = lambda *args: RecognitionResult(execution_trace=trace)
    original, attempts = store.transition, []
    def transition(identity, status, *, outcome=None):
        if status == Lifecycle.RUNNING and identity != recognition_executions(store, context)[0].id and not attempts:
            attempts.append(identity)
            raise ValueError('stage start failed')
        return original(identity, status, outcome=outcome)
    monkeypatch.setattr(store, 'transition', transition)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    operation, = store.children(execution.id)
    assert attempts and operation.status == Lifecycle.COMPLETED and operation.occurrence is not None
    assert execution.status == Lifecycle.COMPLETED


def test_historical_run_all_renders_multiple_grids_and_numbers(app, window, tmp_path, monkeypatch):
    from types import SimpleNamespace

    import skia

    from recognition_lab.recognition.results import Crop, NumericRecognition
    from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
    from recognition_lab.viewer.viewport import ViewportTransform
    from tests.support.cells import board, grids_result, recognition

    recorder, context = prepare(window, tmp_path)
    repository = recorder.repository
    store = repository.store
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    image = window.session.frame.image
    boards = (board(), board(offset=10))
    result = grids_result(*boards)
    result.detections.append(Detection('mine_counter', .8, (12, 12, 20, 16)))
    for grid in result.grids:
        candidate = grid.compact_result.candidate_geometry
        candidate.x_indices = tuple(range(len(candidate.x_edges)))
        candidate.y_indices = tuple(range(len(candidate.y_edges)))

    def span(index, parent, name, start, end):
        return TraceSpan(index, parent, name, start, end, 1, 'worker', 'completed')

    result.execution_trace = ExecutionTrace('all', (
        span(0, None, 'Run All', 0, 100), span(1, 0, 'Detection stage', 1, 10),
        span(2, 0, 'Geometry stage', 11, 20), span(3, 0, 'Cell recognition stage', 21, 50),
        span(4, 3, 'Grid (detection 1)', 22, 30), span(5, 3, 'Grid (detection 2)', 31, 40),
        span(6, 0, 'Numeric recognition stage', 51, 90),
        span(7, 6, 'timer (detection 3)', 52, 60), span(8, 6, 'mine_counter (detection 4)', 61, 70),
    ))
    numeric = {}
    for index, value in ((2, '42'), (3, '007')):
        detection = result.detections[index]
        inference = SimpleNamespace(text=value, original_size=(8, 8), input_size=(16, 16), frame_path=(4, 2))
        numeric[index] = NumericRecognition(inference, image, result, index, detection,
                                            Crop(detection.box, False), None, 4, 'numeric.pt',
                                            None, 'unavailable', 'cpu', 1.)
    window.pipeline.run_all = lambda *args, **kwargs: CompleteRecognition(
        result, 'completed', cell_results={i: recognition(image, result, grid, boards[i])
                                          for i, grid in enumerate(result.grids)},
        numeric_results=numeric, numeric_status='completed')
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    execution, = recognition_executions(store, context)
    operations = store.children(execution.id)
    panel, canvas = window.history_panel, window.canvas
    live_selection = window.session.selection.selected
    live_transform = ViewportTransform(3, 7, 9)
    canvas.set_transform(live_transform)
    live_visualization = canvas.visualization
    live_image = canvas.source_image.tobytes()

    for operation, expected in zip(operations, ((4, 0, 0, 0), (4, 2, 0, 0), (4, 2, 1, 0),
                                                (4, 2, 1, 0), (4, 0, 0, 1), (4, 0, 0, 1)), strict=True):
        assert panel.select_record(operation.id)
        inputs = window.history_viewer.prepared
        assert tuple(map(len, (inputs.detections, inputs.grids, inputs.boards, inputs.numeric_labels))) == expected
    assert panel.select_record(execution.id)
    prepared = window.history_viewer.prepared
    assert len(prepared.boards) == len(prepared.grids) == 2
    assert prepared.numeric_labels == ((2, '42'), (3, '007'))

    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QTreeWidgetItemIterator

    def item_for(kind, index):
        iterator = QTreeWidgetItemIterator(window.result_tree)
        while (item := iterator.value()) is not None:
            identity = item.data(0, Qt.ItemDataRole.UserRole)
            if (identity.kind, identity.index) == (kind, index):
                return item
            iterator += 1
        raise AssertionError((kind, index))

    # The second cell operation has no first-grid output in its filtered view.
    assert panel.select_record(operations[3].id)
    assert window.history_viewer.prepared.board_indices == (1,)
    assert item_for('cell', 1).parent() is item_for('geometry', 1)
    assert panel.select_record(execution.id)
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    historical_transform = ViewportTransform(4, 11, 13)
    canvas.set_transform(historical_transform)
    geometry = item_for('geometry', 1)
    window.result_tree.setCurrentItem(geometry)
    assert window.visualization_state.scope.grids == frozenset({1})
    window.result_tree.setCurrentItem(item_for('lattice', 1))
    assert window.visualization_state.scope.grids == frozenset({1})
    from recognition_lab.viewer import rendering

    with monkeypatch.context() as patch:
        rendered_edges = []
        patch.setattr(rendering, 'draw_grid_geometry',
                      lambda canvas, edges, *args: rendered_edges.append(edges))
        window.layer_widgets['boundaries'].setChecked(True)
        canvas.visualization(skia.Surface(64, 40).getCanvas(), 4, 1)
        assert rendered_edges == [window.history_viewer.prepared.grids[1].candidate_edges]
    assert canvas.transform == historical_transform
    assert panel.tree.currentItem() is panel.items[execution.id]
    assert window.session.selection.selected == live_selection
    assert window.inspector_pages.currentWidget() is window._inspector_widgets['properties']
    cells = item_for('cell', 1)
    window.result_tree.setCurrentItem(cells)
    assert window.visualization_state.scope.detections == frozenset({1})
    assert any(section.title == 'Cell recognition' for section in window.inspector_controller.sections)
    window.result_tree.setCurrentItem(item_for('numeric', 3))
    props = {prop.name: prop.value for section in window.inspector_controller.sections
             for prop in section.properties}
    assert (props['Text'], props['Value'], props['Confidence']) == ('007', '7', 'Unavailable')
    window.explorer_tabs.setCurrentWidget(panel)
    assert window.inspector_pages.currentWidget() is window.history_inspector
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    assert window.result_tree.currentItem() is item_for('numeric', 3)
    assert window.history_viewer.active
    window.result_tree.setCurrentItem(item_for('overview', 0))
    tree_root = window.result_tree.topLevelItem(0)

    calls = []
    payload = repository.payload
    monkeypatch.setattr(repository, 'payload', lambda identity: (calls.append(identity), payload(identity))[1])
    canvas.set_transform(ViewportTransform(2, 0, 0))
    transform, historical_image = canvas.transform, canvas.source_image

    def rendered_pixels():
        surface = skia.Surface(64, 40)
        canvas.visualization(surface.getCanvas(), 2, 1)
        return surface.makeImageSnapshot().tobytes()

    window.cell_visible.setChecked(True)
    window.cell_overlay.setCurrentText('Predicted states')
    states = rendered_pixels()
    window.cell_overlay.setCurrentText('Confidence')
    assert rendered_pixels() != states
    window.cell_opacity.setValue(0)
    assert rendered_pixels() != states
    window.layer_widgets['detections'].setChecked(False)
    window.show_overlays.setChecked(False)
    assert not canvas.overlays_visible
    window.show_overlays.setChecked(True)
    window.history_viewer.refresh()
    assert not calls and window.history_viewer.prepared.numeric_labels == prepared.numeric_labels
    assert window.result_tree.topLevelItem(0) is tree_root
    assert canvas.transform == transform and canvas.source_image is historical_image
    assert window.session.result is result and window.session.selection.selected == live_selection
    assert recognition_executions(store, context) == (execution,)
    panel.return_to_live()
    assert canvas.source_image.tobytes() == live_image and canvas.transform == live_transform
    assert canvas.visualization is not None and canvas.visualization is not live_visualization
    assert window.session.result is result and window.session.selection.selected == live_selection

    # A standalone numeric API call consumes the exact existing detection set.
    from dataclasses import replace

    selection = window.session.selection
    selection.select(selection.snapshot.detection_id(2))
    trace = ExecutionTrace('numeric', (span(0, None, 'Numeric recognition API', 1, 10),))
    window.pipeline.recognize_numeric = lambda *args: replace(numeric[2], execution_trace=trace)
    window.recognition_controller.run_numeric()
    deliver(app, window.operations)
    _, numeric_execution = recognition_executions(store, context)
    numeric_operation, = store.children(numeric_execution.id)
    detection = window.recognition_history.live_artifact('detection')
    assert detection in store.input_artifacts(numeric_operation.id)
    assert panel.select_record(numeric_operation.id)
    assert window.history_viewer.prepared.numeric_labels == ((2, '42'),)
    assert not window.history_viewer.prepared.grids


def test_historical_detection_identity_refresh_and_clear(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    repository = recorder.repository
    store = repository.store
    panel = window.history_panel
    tree = window.result_tree
    window.pipeline.detect = lambda *args: RecognitionResult([Detection('timer', 0., (1, 2, 6, 9))])
    for _ in range(2):
        window.recognition_controller.run('yolo')
        deliver(app, window.operations)
    first, second = recognition_executions(store, context)
    window.load_image(tmp_path / 'board.png')
    next_context = recorder.current_context
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    third, = recognition_executions(store, next_context)
    live = window.session.selection
    snapshot = live.snapshot
    live.select(snapshot.detection_id(0))
    window.refresh_snapshot()
    monkeypatch.setattr(window.pipeline, 'detect', lambda *args: pytest.fail('Historical inference'))

    assert panel.select_record(context.id)
    assert tree.topLevelItemCount() == 0
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    identities = []
    for record in (first, second, third):
        assert panel.select_record(record.id)
        root = tree.topLevelItem(0)
        assert tree.currentItem() is root
        tree.setCurrentItem(root.child(0).child(0))
        identities.append(window.history_viewer.presentation.selected)
        props = {prop.name: prop.value for section in window.inspector_controller.sections
                 for prop in section.properties}
        assert props['Confidence'] == '0.0'
        assert props['Class ID'] == 'Unavailable'
        window.history_viewer.refresh()
        assert tree.topLevelItem(0) is root
    assert len(set(identities)) == 3
    assert identities[0].snapshot[0] == identities[1].snapshot[0] != identities[2].snapshot[0]
    artifact, = store.execution_output_artifacts(third.id)
    repository._payloads.pop(artifact.id)
    window.history_viewer.refresh()
    assert window.history_viewer.active
    assert tree.topLevelItemCount() == 0

    assert panel.select_record(first.id)
    root = tree.topLevelItem(0)
    tree.setCurrentItem(root.child(0).child(0))
    window.clear_history()
    assert not window.history_viewer.active
    assert live.snapshot is snapshot and live.selected == snapshot.detection_id(0)
    assert window.inspector_pages.currentWidget() is window._inspector_widgets['properties']


def test_historical_observation_switch_and_ambiguous_artifact(window, tmp_path, monkeypatch):
    from recognition_lab.history.result_snapshots import grid_result_snapshot

    recorder, context = prepare(window, tmp_path)
    repo = recorder.repository
    store = repo.store
    image, *_ = store.initial_artifacts(context.id)
    equal_image = repo.record_image_observation(context.id, window.session.frame.image)
    run = store.create_execution(context.id, 'Recognition')
    store.transition(run.id, Lifecycle.RUNNING)
    for observation in (image, equal_image):
        store.add_input(run.id, observation.id)
        operation = store.create_operation(run.id, 'Detection', category='detection')
        store.add_input(operation.id, observation.id)
        store.transition(operation.id, Lifecycle.RUNNING)
        result = RecognitionResult([Detection('timer', 0.5, (1, 2, 6, 9))])
        repo.record_result_payload(context.id, 'recognition_detection',
                                   grid_result_snapshot(result), producer_id=operation.id)
        store.transition(operation.id, Lifecycle.FAILED)
    for status in (Lifecycle.SKIPPED, Lifecycle.CANCELLED):
        operation = store.create_operation(run.id, status.value, category='detection')
        store.add_input(operation.id, image.id)
        store.transition(operation.id, status)

    ambiguous = repo.record_result_payload(
        context.id, 'recognition_detection',
        grid_result_snapshot(RecognitionResult([Detection('grid', 0.9, (1, 2, 6, 9))])),
        producer_id=run.id)
    store.transition(run.id, Lifecycle.FAILED)
    panel, viewer, tree = window.history_panel, window.history_viewer, window.result_tree
    assert panel.select_record(run.id)
    assert any(item.reference == ambiguous and item.observation_status == 'ambiguous'
               for item in viewer.state.artifacts)
    assert viewer.prepared.detections[0].name == 'timer'
    first_root = tree.topLevelItem(0)
    tree.setCurrentItem(first_root.child(0).child(0))
    first_id = viewer.presentation.selected
    viewer.mode.setCurrentIndex(1)
    assert viewer.record.id == run.id
    assert viewer.prepared.detections[0].name == 'timer'
    second_root = tree.topLevelItem(0)
    assert tree.currentItem() is second_root
    tree.setCurrentItem(second_root.child(0).child(0))
    assert viewer.presentation.selected.snapshot[0] != first_id.snapshot[0]
    from recognition_lab.inspection import history_viewer
    from recognition_lab.viewer.viewport import ViewportTransform

    def unexpected_resolution(*args):
        pytest.fail('Reordering should not resolve historical artifacts')

    canvas = window.canvas
    canvas.set_transform(ViewportTransform(2, 7, 11))
    inspector = window.history_inspector.properties.topLevelItem(0)
    image, overlay, transform = canvas.source_image, canvas.visualization, canvas.transform
    selection = tree.currentItem()
    presentation = viewer.presentation
    with monkeypatch.context() as patch:
        patch.setattr(history_viewer, 'resolve_state', unexpected_resolution)
        for _ in range(2):
            panel.order_button.click()
            assert panel.tree.currentItem() is panel.items[run.id]
            assert viewer.mode.currentIndex() == 1
            assert viewer.presentation is presentation and tree.currentItem() is selection
            assert window.history_inspector.properties.topLevelItem(0) is inspector
            assert canvas.source_image is image and canvas.visualization is overlay
            assert canvas.transform == transform

    for operation in store.children(run.id)[-2:]:
        assert panel.select_record(operation.id)
        assert tree.topLevelItemCount() == 0


def test_execution_captures_evidence_policy_before_async_delivery(app, window, tmp_path):
    from dataclasses import FrozenInstanceError

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    calls = []

    def detect(*args):
        result = RecognitionResult([Detection('grid', .9, (1, 2, 10, 12))])
        calls.append(result)
        return result

    window.pipeline.detect = detect
    combo = window.configuration_dialog.evidence_policy
    acquisition, = store.children(context.id)
    assert acquisition.recognition_evidence_policy is None
    window.history_inspector.set_record(acquisition)
    properties = window.history_inspector.properties
    assert properties.findItems('Recognition evidence recording', ui.Qt.MatchFlag.MatchExactly)[0].text(1) == 'Not recorded'

    for current, subsequent in zip(
        (RecordingPolicy.ESSENTIAL, RecordingPolicy.FULL, RecordingPolicy.DETAILED),
        (RecordingPolicy.FULL, RecordingPolicy.DETAILED, RecordingPolicy.ESSENTIAL),
    ):
        assert combo.currentData() == current.value
        window.recognition_controller.run('yolo')
        running = recognition_executions(store, context)[-1]
        assert running.recognition_evidence_policy is current
        with pytest.raises(FrozenInstanceError):
            running.recognition_evidence_policy = subsequent
        combo.setCurrentIndex(combo.findData(subsequent.value))
        deliver(app, window.operations)
        completed = store.get(running.id)
        assert completed.status == Lifecycle.COMPLETED
        assert completed.recognition_evidence_policy is current
        assert window.session.result.detections == calls[-1].detections
        assert 'recognition_detection' in {
            item.artifact_type for item in store.execution_output_artifacts(completed.id)
        }
        window.history_inspector.set_record(completed)
        assert properties.findItems('Recognition evidence recording', ui.Qt.MatchFlag.MatchExactly)[0].text(1) == current.value.title()

    executions = recognition_executions(store, context)
    assert len(calls) == len(executions) == 3
    assert len({tuple(artifact.artifact_type for artifact in store.execution_output_artifacts(execution.id))
                for execution in executions}) == 1
