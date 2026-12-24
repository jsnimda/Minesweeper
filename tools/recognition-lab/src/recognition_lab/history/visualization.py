"""Prepare image overlays from the selected record's recognition artifacts."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from ..execution import Execution
from ..recognition.results import DetectionResult, GeometryEvidence, GeometryResult
from .result_snapshots import (CellResultSnapshot,
                               NumericResultSnapshot, NumericResultsSnapshot)

DETECTION = 'recognition_detection'
GEOMETRY = 'recognition_geometry'
CELLS = 'recognition_cells'
NUMERIC = 'recognition_numeric'
NUMERIC_AGGREGATE = 'recognition_numeric_aggregate'
KINDS = (DETECTION, GEOMETRY, CELLS, NUMERIC, NUMERIC_AGGREGATE)


@dataclass(frozen=True)
class RecordedGeometry:
    grid: GeometryResult
    detection_index: int

    @property
    def crop(self):
        return self.grid.crop

    @property
    def compact_result(self):
        return self.grid.compact_result

    @property
    def status(self):
        return None if self.compact_result is None else self.compact_result.status

    @property
    def accepted(self):
        return self.grid.accepted_geometry is not None

    @property
    def candidate_edges(self):
        edges = self.grid.candidate_edges
        return None if edges is None else tuple(tuple(axis) for axis in edges)


@dataclass(frozen=True)
class RecordedBoard:
    x_edges: tuple
    y_edges: tuple
    extraction_valid: np.ndarray
    visible_predictions: np.ndarray
    confidence: np.ndarray

    @property
    def rows(self):
        return len(self.y_edges) - 1

    @property
    def columns(self):
        return len(self.x_edges) - 1


@dataclass(frozen=True)
class HistoricalVisualization:
    detections: tuple = ()
    grids: tuple = ()
    boards: tuple = ()
    numeric_labels: tuple = ()
    detection_artifact: str | None = None
    geometry_artifact: str | None = None
    cell_results: tuple = ()
    numeric_results: tuple = ()
    board_indices: tuple = ()
    reused_geometry: bool = False


def standalone_solver(record):
    return isinstance(record, Execution) and record.name == 'solver analysis'


def visualization_key(repository, state, observation_id):
    """Only recognition relationships relevant to this observation invalidate preparation."""
    return tuple(
        (item, tuple((ref.artifact_type, ref.id) for ref in
                     repository.store.input_artifacts(item.reference.producer_id)
                     if ref.artifact_type in KINDS) if item.reference.producer_id is not None else ())
        for item in state.results_for(observation_id) if item.reference.artifact_type in KINDS
    )


def prepare_visualization(repository, key, *, reuse=None):
    artifacts = tuple(item for item, _ in key)
    by_id = {item.reference.id: item for item in artifacts}
    inputs = {item.reference.id: references for item, references in key}

    def candidates(kind):
        return [item for item in artifacts if item.reference.artifact_type == kind]

    def dependency(item, kind):
        matches = [identity for artifact_type, identity in inputs[item.reference.id] if artifact_type == kind]
        return by_id.get(matches[0]) if len(matches) == 1 else None

    def load(item, expected):
        if item is not None and item.available:
            try:
                value = repository.payload(item.reference.id)
            except (KeyError, ValueError):
                return None
            if isinstance(value, expected):
                return value
        return None

    def unique(items):
        return items[0] if len(items) == 1 else None

    geometry = unique(candidates(GEOMETRY))
    detection = unique(candidates(DETECTION))
    cell_items = candidates(CELLS)
    numeric_items = candidates(NUMERIC)

    detected = load(detection, DetectionResult)
    fitted = load(geometry, GeometryEvidence)
    binding = repository.geometry_binding(geometry.reference.id) if fitted is not None else None
    detections = detected.detections if detected is not None else ()
    if fitted is not None and detected is not None and (
            fitted.detection is not detected or binding.detection_id != detection.reference.id):
        fitted = binding = None
    indices = binding.detection_indices if binding is not None else None
    grid_indices = binding.grid_indices if binding is not None else None
    carried = grid_indices is not None
    if reuse is not None and fitted is not None and geometry.reference == reuse[1]:
        indices, grid_indices = (reuse[2],), (reuse[3],)
        carried = True
    if indices is not None and detected is not None:
        detections = tuple(detections[index] for index in indices)
    grids = ()
    if fitted is not None:
        if grid_indices is None:
            grids = tuple(RecordedGeometry(grid, grid.detection_index) for grid in fitted.grids)
        else:
            grids = tuple(RecordedGeometry(fitted.grids[index], local) for local, index in enumerate(grid_indices))
    grid_counts = Counter(grid.detection_index for grid in grids)
    accepted = {grid.detection_index: grid.candidate_edges for grid in grids
                if grid.accepted and grid_counts[grid.detection_index] == 1}

    boards = []
    board_indices = []
    cells = []
    if geometry is None or detection is None:
        cells = [(item.reference.id, value) for item in cell_items
                 if (value := load(item, CellResultSnapshot)) is not None]
    else:
        values = [(item.reference.id, load(item, CellResultSnapshot)) for item in cell_items
                  if dependency(item, GEOMETRY) == geometry
                  and (dependency(item, DETECTION) == detection
                       or (not any(kind == DETECTION for kind, _ in inputs[item.reference.id])
                           and fitted is not None and fitted.detection is detected))]
        counts = Counter(value.detection_index for _, value in values if value is not None)
        for artifact, value in values:
            if value is not None:
                cells.append((artifact, value))
            if (value is not None and value.scope == 'full' and not value.carried_forward
                    and counts[value.detection_index] == 1
                    and accepted.get(value.detection_index) == (value.x_edges, value.y_edges)):
                board_indices.append(value.detection_index)
                boards.append(RecordedBoard(value.x_edges, value.y_edges, np.asarray(value.extraction_valid),
                                            np.asarray(value.predictions),
                                            np.asarray(value.visible_probabilities).max(axis=-1)))

    def compatible_numeric(value):
        return (value is not None and 0 <= value.detection_index < len(detections)
                and detections[value.detection_index].name in ('timer', 'mine_counter')
                and value.detection_name in (None, detections[value.detection_index].name))

    values = [(item.reference.id, value) for item in numeric_items
              if detection is not None and dependency(item, DETECTION) == detection
              and compatible_numeric(value := load(item, NumericResultSnapshot))]
    individual_indices = {value.detection_index for _, value in values}
    if detected is not None:
        for item in candidates(NUMERIC_AGGREGATE):
            aggregate = load(item, NumericResultsSnapshot)
            if aggregate is not None and aggregate.detection_artifact == detection.reference.id:
                values.extend((item.reference.id, value) for value in aggregate.results
                              if compatible_numeric(value) and value.detection_index not in individual_indices)
    counts = Counter(value.detection_index for _, value in values)
    labels = tuple((value.detection_index, value.text) for _, value in values
                   if counts[value.detection_index] == 1)
    return HistoricalVisualization(
        detections, grids, tuple(boards), labels,
        detection.reference.id if detected is not None else None,
        geometry.reference.id if fitted is not None else None,
        tuple(cells), tuple(values),
        tuple(board_indices), carried,
    )
