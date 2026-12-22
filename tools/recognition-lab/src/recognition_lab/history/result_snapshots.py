"""Value-only snapshots for recognition results; no runtime owners are retained.

These functions do not register artifacts or choose which outputs a workflow
produced. The caller must make that distinction at the result delivery boundary.
"""
from dataclasses import dataclass

import numpy as np

from ..execution.evidence import EvidenceOrigin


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
class DetectionSnapshot:
    name: str
    confidence: float
    box: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class GeometrySnapshot:
    detection_index: int
    crop_box: tuple[int, ...]
    crop_clipped: bool
    status: str | None
    reasons: tuple[str, ...]
    x_edges: tuple[float, ...] | None
    y_edges: tuple[float, ...] | None
    x_indices: tuple[int, ...] | None
    y_indices: tuple[int, ...] | None

    @property
    def box(self):
        return self.crop_box


@dataclass(frozen=True, slots=True)
class GridResultSnapshot:
    detections: tuple[DetectionSnapshot, ...]
    grids: tuple[GeometrySnapshot, ...]
    job_scope: str | None
    carried_geometry: bool
    detections_reused: bool = False


def grid_result_snapshot(result, *, detections_reused=False, include_geometry=True):
    detections = () if detections_reused else tuple(DetectionSnapshot(d.name, float(d.confidence), tuple(float(v) for v in d.box)) for d in result.detections)
    grids = []
    for grid in result.grids if include_geometry else ():
        compact = grid.compact_result
        candidate = None if compact is None else compact.candidate_geometry
        grids.append(GeometrySnapshot(
            int(grid.detection_index), tuple(int(v) for v in grid.crop.box), bool(grid.crop.clipped),
            None if compact is None else compact.status,
            () if compact is None else tuple(compact.reasons),
            None if candidate is None else _values(candidate.x_edges),
            None if candidate is None else _values(candidate.y_edges),
            None if candidate is None else tuple(int(v) for v in candidate.x_indices),
            None if candidate is None else tuple(int(v) for v in candidate.y_indices)))
    return GridResultSnapshot(detections, tuple(grids), result.job_scope, result.carried_geometry, detections_reused)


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
    carried_forward: bool
    scope: str = 'full'
    requested_indices: tuple[int, ...] | None = None
    encoded_indices: tuple[int, ...] | None = None


def cell_result_snapshot(result, *, incremental=False):
    board = result.board
    workload = getattr(board, 'incremental_workload', None)
    if incremental and (workload is None or not workload.targeted):
        raise ValueError('Incremental result lacks workload scope')
    return CellResultSnapshot(result.grid.detection_index, _values(board.x_edges), _values(board.y_edges),
                              _values(board.extraction_valid), _values(board.visible_predictions),
                              _values(board.visible_probabilities), _values(board.surface_probabilities),
                              _values(board.content_probabilities), result.model_id, result.carried_forward, 'incremental' if incremental else 'full',
                              tuple(workload.requested_indices) if incremental else None,
                              tuple(workload.encoded_indices) if incremental else None)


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


@dataclass(frozen=True, slots=True)
class DenseInspectionSnapshot:
    """Activated channel-first predictions in model-input pixel coordinates."""
    selection_kind: str
    selection_index: int
    selection_subindex: int | None
    channel_names: tuple[str, ...]
    shape: tuple[int, int, int]
    dtype: str
    fields_bytes: bytes
    known_mask_bytes: bytes
    tile_box: tuple[int, ...]
    requested_box: tuple[int, ...]
    source_size: tuple[int, int]
    resized_size: tuple[int, int]
    canvas_size: tuple[int, int]
    offset: tuple[int, int]
    model_id: int
    device: str
    duration_ms: float
    origin: EvidenceOrigin = EvidenceOrigin.DIAGNOSTIC_REINFERENCE

    def fields(self):
        """Return independently owned channel-first values for inspection."""
        return np.frombuffer(self.fields_bytes, dtype=np.dtype(self.dtype)).reshape(self.shape).copy()

    def known_mask(self):
        return np.frombuffer(self.known_mask_bytes, dtype=np.bool_).reshape(self.shape[1:]).copy()


def dense_inspection_snapshot(result):
    from ..inspection.dense_inspection import CHANNEL_NAMES

    request = result.request
    tile, identity, provenance = request.tile, request.identity, request.provenance
    fields = np.asarray(result.fields)
    mask = np.asarray(tile.known_mask)
    if fields.ndim != 3 or fields.shape[0] != len(CHANNEL_NAMES) or fields.dtype != np.float32:
        raise ValueError('Expected float32 channel-first dense predictions')
    if mask.dtype != np.bool_ or mask.shape != fields.shape[1:]:
        raise ValueError('Known mask must match dense prediction dimensions')
    transform = tile.crop_transform
    return DenseInspectionSnapshot(identity.kind, identity.index, identity.subindex, CHANNEL_NAMES,
                                   tuple(fields.shape), fields.dtype.str, fields.tobytes(order='C'),
                                   mask.tobytes(order='C'), tuple(tile.box), tuple(tile.requested_box),
                                   tuple(transform.source_size), tuple(transform.resized_size),
                                   tuple(transform.canvas_size), tuple(transform.offset),
                                   provenance.model_id, provenance.resolved_device, float(result.duration_ms))
