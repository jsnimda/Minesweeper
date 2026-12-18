import numpy as np
from PIL import Image

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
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


def test_run_all_and_independent_repeated_actions(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    result = lambda: RecognitionResult([Detection('grid', .9, (1, 2, 10, 12))])
    window.pipeline.run_all = lambda *args: CompleteRecognition(result(), None, 'no_model')
    window.pipeline.detect = lambda *args: result()
    store = recorder.repository.store
    image = store.initial_artifacts(context.id)[0]
    window.recognition_controller.run('all')
    running, = store.children(context.id)
    assert running.status == Lifecycle.RUNNING and store.input_artifacts(running.id) == (image,)
    deliver(app, window.operations)
    assert store.get(running.id).status == Lifecycle.COMPLETED
    for _ in range(2):
        window.recognition_controller.run('yolo')
        deliver(app, window.operations)
    executions = store.children(context.id)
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
    failed, = store.children(context.id)
    assert failed.status == Lifecycle.FAILED and failed.outcome.code == 'worker_failure'
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    window.set_frame(Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'replacement'))
    deliver(app, window.operations)
    assert store.children(context.id)[1].status == Lifecycle.CANCELLED


def test_missing_context_rejected_request_and_recording_failure(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult()
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    window.recognition_controller.run('geometry')
    # Geometry without a grid is rejected before the worker is scheduled.
    assert store.children(context.id) == ()
    monkeypatch.setattr(recorder, 'image_for_frame', lambda frame: (_ for _ in ()).throw(ValueError('storage failed')))
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    assert window.session.result is not None and store.children(context.id) == ()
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
    execution, = store.children(context.id)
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
    execution, = store.children(context.id)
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
    success, failure = store.children(context.id)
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
    first, = store.children(context.id)
    assert first.status == Lifecycle.RUNNING and window.session.result is not None
    assert 'persistent failure' in window.session_log.text()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    first, second = store.children(context.id)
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
    execution, = store.children(context.id)
    assert execution.status == Lifecycle.CANCELLED and execution.outcome.code == 'recording_failed'
    assert len(cancelled) == 2 and cancelled[0][1] == cancelled[1][1]
    assert window.session.result is not None


def test_effective_configuration_snapshots_for_run_all_and_repeated_detection(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.model_controls.conf.setValue(.31)
    window.model_controls.imgsz.setValue(640)
    window.model_controls.padding.setValue(11)
    window.pipeline.run_all = lambda *args: CompleteRecognition(RecognitionResult(), None, 'no_model')
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('all')
    all_run, = store.children(context.id)
    config = all_run.configuration.values
    assert config['workflow'] == 'all'
    assert config['models']['yolo']['id'] == 1
    assert config['detection']['confidence'] == .31
    assert config['detection']['image_size'] == 640
    assert config['geometry']['padding'] == 11
    assert config['detection']['device'] == 'cpu'
    deliver(app, window.operations)
    window.model_controls.conf.setValue(.52)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    window.model_controls.conf.setValue(.76)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    _, first, second = store.children(context.id)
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
    assert store.children(context.id) == ()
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
    first, = store.children(context.id)
    image, = store.input_artifacts(first.id)
    artifact, = store.output_artifacts(first.id)
    assert store.artifact_producer(artifact.id) == first
    assert artifact.artifact_type == 'recognition_grid'
    result.detections[0].confidence = .1
    assert recorder.repository.payload(artifact.id).detections[0].confidence == .9
    window.pipeline.phase = object()
    window.pipeline.geometry = lambda image, previous, settings: RecognitionResult(list(previous.detections))
    window.recognition_controller.run('geometry')
    deliver(app, window.operations)
    geometry = store.children(context.id)[1]
    geometry_ref, = store.output_artifacts(geometry.id)
    value = recorder.repository.payload(geometry_ref.id)
    assert value.detections_reused and value.detections == ()
    assert store.input_artifacts(geometry.id) == (image,)
    window.pipeline.run_all = lambda *args: CompleteRecognition(RecognitionResult([Detection('grid', .8, (1, 2, 5, 6))]), None, 'no_model')
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    run = store.children(context.id)[2]
    output, = store.output_artifacts(run.id)
    assert output.id != artifact.id and store.artifact_producer(output.id) == run
    assert not recorder.repository.payload(output.id).detections_reused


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
    first, = store.children(context.id)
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
    second = store.children(context.id)[1]
    assert second.status == Lifecycle.COMPLETED and len(store.output_artifacts(second.id)) == 1


def test_obsolete_result_has_no_output(app, window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    window.set_frame(Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'replacement'))
    deliver(app, window.operations)
    execution, = store.children(context.id)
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
    def run_all(*args):
        prediction = board()
        result = grids_result(prediction)
        candidate = result.grids[0].compact_result.candidate_geometry
        candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
        cell = recognition(image, result, result.grids[0], prediction)
        result.detections.append(Detection('timer', .8, (2, 2, 5, 6)))
        inference = SimpleNamespace(text='42', original_size=(8, 8), input_size=(16, 16), frame_path=(4, 2))
        numeric = NumericRecognition(inference, image, result, 1, result.detections[1], Crop((0, 12, 8, 16), False),
                                     None, 4, 'numeric.pt', None, 'unavailable', 'cpu', 1.)
        return CompleteRecognition(result, cell, 'completed', numeric_results={1: numeric},
                                   numeric_errors={2: ('partial numeric failure', 'detail')}, numeric_status='completed')
    window.pipeline.run_all = run_all
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    execution, = store.children(context.id)
    artifacts = store.output_artifacts(execution.id)
    assert [item.artifact_type for item in artifacts] == ['recognition_grid', 'recognition_cells', 'recognition_numeric']
    assert all(store.artifact_producer(item.id) == execution for item in artifacts)
    assert recorder.repository.payload(artifacts[2].id).text == '42'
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
    execution, = store.children(context.id)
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
        if artifact_type == 'recognition_grid':
            raise ValueError('artifact creation failed')
        return original(context_id, artifact_type, **kwargs)
    monkeypatch.setattr(store, 'create_artifact', create)
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = store.children(context.id)
    assert execution.status == Lifecycle.COMPLETED and store.output_artifacts(execution.id) == ()
    assert window.session.result is not None
    assert 'artifact creation failed' in window.session_log.text()
