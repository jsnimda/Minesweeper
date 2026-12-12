"""Small accepted geometries and cell predictions with matching source identities."""
from types import SimpleNamespace

import numpy as np

from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.provenance import DetectionProvenance, GeometryProvenance
from recognition_lab.recognition.results import CellRecognition, Crop, Detection, GeometryResult, RecognitionResult


def board(factorized=True, *, offset=0):
    rows, columns = 2, 3
    x, y = np.array([2.25, 4.5, 8.25, 9.5]), np.array([1.5, 3.25, 8.75])
    x += offset
    rectangles = np.empty((rows, columns, 4), np.float64)
    rectangles[..., 0], rectangles[..., 2] = x[:-1], x[1:]
    rectangles[..., 1], rectangles[..., 3] = y[:-1, None], y[1:, None]
    images = np.arange(rows * columns * 32 * 32 * 3, dtype=np.uint32).astype(np.uint8).reshape(rows, columns, 32, 32, 3)
    visible = np.zeros((rows, columns, 16)); visible[..., 0] = .5; visible[..., 1:3] = .25
    return SimpleNamespace(rows=rows, columns=columns, x_edges=x, y_edges=y,
        source_rectangles=rectangles, cell_images=images,
        extraction_valid=np.array([[True, False, True], [True, True, True]]),
        visible_predictions=np.arange(rows * columns).reshape(rows, columns), visible_probabilities=visible, confidence=visible.max(axis=-1),
        surface_probabilities=np.tile([.25, .75], (rows, columns, 1)) if factorized else None,
        content_probabilities=np.full((rows, columns, 15), 1/15) if factorized else None,
        invalid_mass=np.full((rows, columns), .125) if factorized else None)


def cell_pipeline():
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 1
    pipeline.phase, pipeline.phase_id = object(), 2
    pipeline.cell, pipeline.cell_id = object(), 3
    return pipeline


def geometry(index, prediction):
    x, y = prediction.x_edges, prediction.y_edges
    bounds = (x[0], y[0], x[-1], y[-1])
    crop = Crop((int(x[0]), int(y[0]), int(x[-1]) + 1, int(y[-1]) + 1), False)
    candidate = SimpleNamespace(rows=prediction.rows, columns=prediction.columns, x_edges=x, y_edges=y)
    search = SimpleNamespace(trials=(), termination='accepted', domain=crop.box, selected_trial=None, selected_scale=1.)
    compact = SimpleNamespace(accepted=True, status='accepted', reasons=(), final_lattice=None,
                              candidate_geometry=candidate, physical_box=bounds, search=search, selected_scale=1.,
                              validation=None, plan=None, boundary_search=None, final_model_calls=0, reused_predictions=0)
    return GeometryResult(index, crop, compact)


def grids_result(*boards):
    grids = [geometry(i, b) for i, b in enumerate(boards)]
    detections = [Detection('grid', .9, grid.crop.box) for grid in grids]
    detections.append(Detection('timer', .8, (0, 12, 8, 16)))
    return RecognitionResult(detections, grids,
                             detection_provenance=DetectionProvenance('cpu', 'cpu', '/d', 1, 1280, .25),
                             geometry_provenance=GeometryProvenance('cpu', 'cpu', '/g', 2, 0, 8))


def recognition(image, result, grid, prediction, model_id=3, duration=25.):
    return CellRecognition(prediction, image, result, grid, model_id, '/cell', 'digest', 'available', duration, 'cpu')


def publish(state, value):
    identity = state.snapshot.id_for_grid(value.grid)
    assert state.publish_cell_result(identity, value)
    return value


def recognized_selection(prediction):
    image = object()
    result = grids_result(prediction)
    state = RecognitionSelection()
    state.bind_cell_context(lambda: image, cell_pipeline())
    state.replace(result, fallback_to_first_grid=True)
    publish(state, recognition(image, result, result.grids[0], prediction))
    return state
