"""Value-only snapshots for recognition results; no runtime owners are retained.

These functions do not register artifacts or choose which outputs a workflow
produced. The caller must make that distinction at the result delivery boundary.
"""
from dataclasses import dataclass

import numpy as np



def _values(array):
    """Convert numeric arrays to immutable nested tuples of Python scalars."""
    if array is None:
        return None
    array = np.asarray(array)
    if array.dtype.kind not in 'biuf':
        raise TypeError('Expected numeric prediction values')
    def freeze(value):
        if isinstance(value, list):
            return tuple(freeze(item) for item in value)
        return value
    return freeze(array.tolist())


@dataclass(frozen=True, slots=True)
class CellResultSnapshot:
    detection_index: int
    x_edges: tuple
    y_edges: tuple
    extraction_valid: tuple
    predictions: tuple
    visible_probabilities: tuple
    surface_probabilities: tuple | None
    content_probabilities: tuple | None
    model_id: int

def cell_result_snapshot(result):
    board = result.board
    return CellResultSnapshot(result.grid.detection_index, _values(board.x_edges), _values(board.y_edges),
                              _values(board.extraction_valid), _values(board.visible_predictions),
                              _values(board.visible_probabilities), _values(board.surface_probabilities),
                              _values(board.content_probabilities), result.model_id)


@dataclass(frozen=True, slots=True)
class NumericResultSnapshot:
    detection_index: int
    text: str
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    frame_path: tuple[int, ...]
    crop_box: tuple[int, ...]
    crop_clipped: bool
    model_id: int
    detection_name: str | None = None


def numeric_result_snapshot(result):
    inference = result.inference
    return NumericResultSnapshot(result.detection_index, inference.text, tuple(inference.original_size),
                                 tuple(inference.input_size), tuple(inference.frame_path),
                                 tuple(result.crop.box), result.crop.clipped, result.model_id,
                                 getattr(getattr(result, 'detection', None), 'name', None))


@dataclass(frozen=True, slots=True)
class NumericResultsSnapshot:
    """Returned numeric values whose individual producing attempt is unknown."""
    results: tuple[NumericResultSnapshot, ...]
    detection_artifact: str | None = None
