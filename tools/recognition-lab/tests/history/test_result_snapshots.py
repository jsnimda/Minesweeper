from types import SimpleNamespace

import numpy as np

from recognition_lab.history.result_snapshots import cell_result_snapshot, grid_result_snapshot, numeric_result_snapshot
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult


def test_grid_snapshot_retains_fractional_geometry_independent_of_live_values():
    edges = np.array([2.25, 5.75, 9.5])
    candidate = SimpleNamespace(x_edges=edges, y_edges=np.array([1.5, 7.0]), x_indices=(0, 2), y_indices=(0, 1))
    compact = SimpleNamespace(candidate_geometry=candidate, status='accepted', reasons=())
    result = RecognitionResult([Detection('grid', .8, (1.25, 2., 10., 8.))],
                               [GeometryResult(0, Crop((1, 2, 10, 8), False), compact)])
    snapshot = grid_result_snapshot(result)
    edges[:] = 0
    result.detections[0].confidence = .1
    assert snapshot.grids[0].x_edges == (2.25, 5.75, 9.5)
    assert snapshot.detections[0].confidence == .8


def test_cell_and_numeric_snapshots_copy_only_value_evidence():
    probs = np.array([[[.25, .75]]])
    board = SimpleNamespace(x_edges=np.array([1., 4.]), y_edges=np.array([2., 6.]),
                            extraction_valid=np.array([[True]]), visible_predictions=np.array([[1]]),
                            visible_probabilities=probs, surface_probabilities=None, content_probabilities=None)
    cell = SimpleNamespace(board=board, grid=SimpleNamespace(detection_index=2), model_id=4, carried_forward=False)
    snapshot = cell_result_snapshot(cell)
    probs[:] = 0
    assert snapshot.visible_probabilities == (((.25, .75),),)
    inference = SimpleNamespace(text='123', original_size=(10, 8), input_size=(20, 16), frame_path=(1, 2, 3))
    numeric = SimpleNamespace(inference=inference, detection_index=1, crop=Crop((1, 2, 3, 4), False), model_id=7)
    assert numeric_result_snapshot(numeric).text == '123'


def test_incremental_snapshot_preserves_computed_and_reused_scope():
    from cell_recognition.incremental import IncrementalWorkload
    board = SimpleNamespace(x_edges=np.array([0., 1., 2.]), y_edges=np.array([0., 1.]),
                            extraction_valid=np.array([[True, True]]), visible_predictions=np.array([[0, 1]]),
                            visible_probabilities=np.array([[[.9, .1], [.2, .8]]]),
                            surface_probabilities=None, content_probabilities=None,
                            incremental_workload=IncrementalWorkload(2, (0, 1), (1,)))
    cell = SimpleNamespace(board=board, grid=SimpleNamespace(detection_index=0), model_id=4, carried_forward=False)
    snapshot = cell_result_snapshot(cell, incremental=True)
    assert snapshot.scope == 'incremental'
    assert snapshot.requested_indices == (0, 1) and snapshot.encoded_indices == (1,)
    board.visible_predictions[:] = 0
    assert snapshot.predictions == ((0, 1),)


def test_cell_and_numeric_result_registration():
    from recognition_lab.capture.frame import Frame
    from recognition_lab.execution import Lifecycle
    from recognition_lab.history.recording import HistoryRecorder
    from recognition_lab.history.recognition import RecognitionExecutionRecorder

    recorder = HistoryRecorder()
    frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), None, 'frame')
    context = recorder.record_file(frame, 'board.png')
    tracker = RecognitionExecutionRecorder(recorder, lambda *args: None)
    operation = SimpleNamespace(job=1, label='cell recognition', history_configuration=lambda: {'cell': {'incremental': True}})
    tracker.started(operation, frame)
    from cell_recognition.incremental import IncrementalWorkload
    board = SimpleNamespace(x_edges=np.array([0., 1.]), y_edges=np.array([0., 1.]),
                            extraction_valid=np.array([[True]]), visible_predictions=np.array([[1]]),
                            visible_probabilities=np.array([[[.2, .8]]]), surface_probabilities=None,
                            content_probabilities=None, incremental_workload=IncrementalWorkload(1, (0,), (0,)))
    cell = SimpleNamespace(board=board, grid=SimpleNamespace(detection_index=0), model_id=4, carried_forward=False)
    tracker.record_result(1, 'cell', cell)
    tracker.succeeded(operation)
    execution, = recorder.repository.store.children(context.id)
    artifact, = recorder.repository.store.output_artifacts(execution.id)
    assert execution.status == Lifecycle.COMPLETED
    assert recorder.repository.payload(artifact.id).encoded_indices == (0,)
    operation2 = SimpleNamespace(job=2, label='numeric recognition', history_configuration=lambda: {})
    tracker.started(operation2, frame)
    inference = SimpleNamespace(text='123', original_size=(10, 8), input_size=(20, 16), frame_path=(1, 2, 3))
    numeric = SimpleNamespace(inference=inference, detection_index=1, crop=Crop((1, 2, 3, 4), False), model_id=7)
    tracker.record_result(2, 'numeric', numeric)
    tracker.succeeded(operation2)
    execution2 = recorder.repository.store.children(context.id)[1]
    result, = recorder.repository.store.output_artifacts(execution2.id)
    assert result.artifact_type == 'recognition_numeric'
    assert recorder.repository.payload(result.id).text == '123'
