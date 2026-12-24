"""Prepare image overlays from the selected record's recognition artifacts."""
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np

from ..execution import Execution
from ..recognition.results import DetectionResult
from .result_snapshots import (CellResultSnapshot, GeometrySnapshot, GridResultSnapshot,
                               NumericResultSnapshot, NumericResultsSnapshot)

DETECTION = 'recognition_detection'
GEOMETRY = 'recognition_geometry'
CELLS = 'recognition_cells'
NUMERIC = 'recognition_numeric'
NUMERIC_AGGREGATE = 'recognition_numeric_aggregate'
KINDS = (DETECTION, GEOMETRY, CELLS, NUMERIC, NUMERIC_AGGREGATE)


@dataclass(frozen=True)
class RecordedGeometry:
    crop: GeometrySnapshot
    candidate_edges: tuple | None

    # Boundary searches are not retained in the geometry snapshot.
    boundary_search = None

    @property
    def detection_index(self):
        return self.crop.detection_index

    @property
    def compact_result(self):
        return self

    @property
    def status(self):
        return self.crop.status

    @property
    def accepted(self):
        return self.status == 'accepted'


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
                if reuse is not None and isinstance(value, GridResultSnapshot):
                    detection, geometry, index, grid_index = reuse
                    if item.reference == geometry:
                        value = replace(value, grids=(replace(value.grids[grid_index], detection_index=0),))
                return value
        return None

    def unique(items):
        return items[0] if len(items) == 1 else None

    geometry = unique(candidates(GEOMETRY))
    detection = unique(candidates(DETECTION))
    cell_items = candidates(CELLS)
    numeric_items = candidates(NUMERIC)

    detected = load(detection, DetectionResult)
    detections = detected.detections if detected is not None else ()
    if detected is not None and reuse is not None and detection.reference == reuse[0]:
        detections = (detections[reuse[2]],)
    # Isolated fitted edges can be drawn on their established image. When
    # showing detection too, geometry must reference that exact detection set.
    fitted = (load(geometry, GridResultSnapshot)
              if geometry is not None and (not detections or dependency(geometry, DETECTION) == detection)
              else None)
    grids = tuple(RecordedGeometry(grid, (grid.x_edges, grid.y_edges) if grid.x_edges is not None
                                   and grid.y_edges is not None else None)
                  for grid in fitted.grids) if fitted is not None else ()
    grid_counts = Counter(grid.crop.detection_index for grid in grids)
    accepted = {grid.crop.detection_index: grid.candidate_edges for grid in grids
                if grid.accepted and grid_counts[grid.crop.detection_index] == 1}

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
                           and dependency(geometry, DETECTION) == detection))]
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
        tuple(board_indices), reuse is not None,
    )
