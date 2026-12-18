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
