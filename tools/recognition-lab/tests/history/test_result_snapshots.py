from types import SimpleNamespace

import numpy as np
import pytest

from recognition_lab.capture.frame import Frame
from recognition_lab.history.repository import GeometryBinding, HistoryRepository

from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


def test_shared_geometry_retains_fractional_edges_and_rejected_evidence():
    edges = np.array([2.25, 5.75, 9.5])
    candidate = SimpleNamespace(x_edges=edges, y_edges=np.array([1.5, 7.0]), x_indices=(0, 2), y_indices=(0, 1))
    compact = SimpleNamespace(candidate_geometry=candidate, status='rejected', accepted=False, reasons=('test',))
    grid = GeometryResult(0, Crop((1, 2, 10, 8), False), compact)
    result = RecognitionResult([Detection('grid', .8, (1.25, 2., 10., 8.))], [grid])
    frame = Frame(np.zeros((10, 12, 3), dtype=np.uint8), None, {})
    evidence = result.publish_geometry(frame)
    repo = HistoryRepository()
    context = repo.record_source_acquisition(source_type='test', source_description='test', source=frame, metadata={})
    source, _ = repo.store.initial_artifacts(context.id)
    detection = repo.record_detection(source.id, result.detection_result)
    binding = GeometryBinding(source.id, source.id, detection.id, None, None)
    artifact = repo.record_geometry(evidence, binding)
    assert repo.payload(artifact.id) is result.geometry_evidence is evidence
    assert evidence.source is frame and evidence.detection is result.detection_result
    assert evidence.grids[0] is grid and grid.compact_result is compact
    assert grid.candidate_edges[0] is edges
    assert tuple(edges) == (2.25, 5.75, 9.5)
    with pytest.raises(ValueError):
        edges[:] = 0
    with pytest.raises(AttributeError):
        grid.compact_result = None
    with pytest.raises(TypeError):
        grid.diagnostics['status'] = 'accepted'
    repo.clear()
    assert result.publish_geometry(frame) is evidence


def test_cell_and_numeric_result_registration():
    from recognition_lab.capture.frame import Frame
    from recognition_lab.execution import Lifecycle
    from recognition_lab.history.recording import HistoryRecorder
    from recognition_lab.history.recognition import RecognitionExecutionRecorder

    recorder = HistoryRecorder()
    frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), None, 'frame')
    context = recorder.record_file(frame, 'board.png')
    tracker = RecognitionExecutionRecorder(recorder, lambda *args: None)
    operation = SimpleNamespace(job=1, label='cell recognition', history_configuration=lambda: {})
    tracker.started(operation, frame)
    from tests.support.cells import board, grids_result, recognition

    prediction = board()
    prediction.visible_logits = np.ones_like(prediction.visible_probabilities)
    prediction.surface_logits = None
    source = grids_result(prediction)
    cell = recognition(frame.image, source, source.grids[0], prediction)
    tracker.record_result(1, 'cell', cell)
    tracker.succeeded(operation)
    execution, = recorder.repository.store.children(context.id)
    artifact, = recorder.repository.store.output_artifacts(execution.id)
    assert execution.status == Lifecycle.COMPLETED
    evidence = recorder.repository.payload(artifact.id)
    assert evidence is cell.evidence
    assert evidence.source is frame
    assert evidence.geometry is source.geometry_evidence
    assert evidence.board is prediction
    assert evidence.model_id == 3 and evidence.checkpoint_sha256 == 'digest'
    assert evidence.board.surface_logits is None
    for name in ('visible_predictions', 'visible_probabilities', 'visible_logits', 'invalid_mass',
                 'extraction_valid', 'source_rectangles', 'cell_images'):
        value = getattr(evidence.board, name)
        assert value is getattr(prediction, name)
        assert not value.flags.writeable
    from recognition_lab.history.recognition import ReusedArtifacts
    from tests.support.numeric import numeric_value

    result = RecognitionResult([Detection('timer', .8, (0, 0, 2, 2))])
    value = numeric_value(frame.image, result, 0, '000')
    evidence = value.publish(frame)
    operation2 = SimpleNamespace(job=2, label='numeric recognition', history_configuration=lambda: {},
                                 history_reused_inputs=ReusedArtifacts(result=result, frame=frame, kinds=('detection',)))
    tracker.started(operation2, frame)
    tracker.record_result(2, 'numeric', value)
    tracker.succeeded(operation2)
    execution2 = recorder.repository.store.children(context.id)[1]
    artifact, = recorder.repository.store.output_artifacts(execution2.id)
    assert artifact.artifact_type == 'recognition_numeric'
    assert recorder.repository.payload(artifact.id) is value.evidence is evidence
    assert evidence.value == 0 and evidence.text == '000'
    assert evidence.recognition.crop is value.crop
    assert evidence.recognition.inference is value.inference
    assert not value.inference.frame_logits.flags.writeable
    assert numeric_value(frame.image, result, 0, '000').publish(frame) is not evidence


def test_delayed_cell_recording_uses_the_request_acquisition():
    from recognition_lab.history.recording import HistoryRecorder
    from recognition_lab.history.recognition import RecognitionExecutionRecorder
    from tests.support.cells import board, grids_result, recognition

    recorder = HistoryRecorder()
    old_frame = Frame(np.zeros((20, 20, 3), dtype=np.uint8), None, 'old')
    old_context = recorder.record_file(old_frame, 'old.png')
    tracker = RecognitionExecutionRecorder(recorder, lambda *args: pytest.fail(str(args)))
    operation = SimpleNamespace(job=1, label='cell recognition', history_configuration=lambda: {})
    tracker.started(operation, old_frame)
    original = board()
    old_result = grids_result(original)
    old_cell = recognition(old_frame.image, old_result, old_result.grids[0], original)
    evidence = old_cell.publish(old_frame)

    new_frame = Frame(np.zeros_like(old_frame.image), None, 'new')
    recorder.record_file(new_frame, 'new.png')
    replacement = board()
    new_result = grids_result(replacement)
    new_cell = recognition(new_frame.image, new_result, new_result.grids[0], replacement)
    assert new_cell.publish(new_frame) is not evidence
    np.testing.assert_array_equal(replacement.visible_predictions, original.visible_predictions)

    tracker.record_result(1, 'cell', old_cell)
    tracker.succeeded(operation)
    repo = recorder.repository
    execution, = repo.store.children(old_context.id)
    artifact, = repo.store.output_artifacts(execution.id)
    source, *_ = repo.store.initial_artifacts(old_context.id)
    assert repo.cell_sources(artifact.id)[0] == source.id
    assert repo.payload(artifact.id) is evidence
    assert repo.payload(artifact.id).board.cell_images is original.cell_images
    assert tracker.cell_artifact(old_cell, old_context.id) is artifact
    assert tracker.cell_artifact(new_cell, old_context.id) is None
