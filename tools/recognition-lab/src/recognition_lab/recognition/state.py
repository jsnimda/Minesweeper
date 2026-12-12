"""Snapshot-scoped result hierarchy and the shared recognition selection.

IDs use an opaque snapshot token and positional keys, never prediction values.
Every replacement creates a new snapshot: old IDs cannot resolve in it. A geometry
update may transfer selection to the same detection object; geometry-derived
selections fall back to that detection because their underlying data changed.
The hierarchy holds only metadata and references the authoritative result.
"""
from dataclasses import dataclass

from .results import NumericFailure, NumericRecognition, RecognitionResult


@dataclass(frozen=True)
class ResultId:
    snapshot: object
    kind: str
    index: int  # Geometry index for geometry-derived nodes.
    subindex: int | None = None  # Trial or unique observation index.


@dataclass(frozen=True)
class ResultNode:
    id: ResultId
    children: tuple['ResultNode', ...] = ()


class ResultSnapshot:
    """A read-only index over one result; prediction objects are not copied."""
    def __init__(self, result: RecognitionResult):
        self.result = result
        self._token = object()
        self._nodes = {}
        self._data = {}
        self._detection_indices = {}
        geometry_by_detection = {}
        orphans = []
        for index, grid in enumerate(result.grids):
            children = []
            compact = grid.compact_result
            if compact is not None:
                search = getattr(compact, 'search', None)
                if search is not None:
                    trials = [self._node('trial', index, trial, grid.detection_index, subindex=i)
                              for i, trial in enumerate(search.trials)]
                    children.append(self._node('preliminary', index, search, grid.detection_index, trials))
                plan = getattr(compact, 'plan', None)
                if plan is not None:
                    children.append(self._node('plan', index, plan, grid.detection_index))
                boundary_search = getattr(compact, 'boundary_search', None)
                if boundary_search is not None:
                    observations = [self._node('observation', index, observation, grid.detection_index, subindex=i)
                                    for i, observation in enumerate(boundary_search.observations)]
                    children.append(self._node('observations', index, boundary_search, grid.detection_index, observations))
                lattice = compact.final_lattice
                if lattice is not None:
                    children.append(self._node('lattice', index, lattice, grid.detection_index))
                children.append(self._node('validation', index, compact, grid.detection_index))
            node = self._node('geometry', index, grid, grid.detection_index, children)
            if 0 <= grid.detection_index < len(result.detections) and result.detections[grid.detection_index].name == 'grid':
                geometry_by_detection.setdefault(grid.detection_index, []).append(node)
            else:
                orphans.append(node)
        roots = []
        for index, detection in enumerate(result.detections):
            roots.append(self._node('detection', index, detection, index, geometry_by_detection.get(index, ())))
        self.roots = tuple(roots + orphans)

    def _node(self, kind, index, data, detection_index, children=(), *, subindex=None):
        identity = ResultId(self._token, kind, index, subindex)
        node = ResultNode(identity, tuple(children))
        self._nodes[identity] = node
        self._data[identity] = data
        if 0 <= detection_index < len(self.result.detections) and (kind == 'detection' or self.result.detections[detection_index].name == 'grid'):
            self._detection_indices[identity] = detection_index
        return node

    def node(self, identity):
        return self._nodes.get(identity) if isinstance(identity, ResultId) else None

    def resolve(self, identity):
        return self._data.get(identity) if isinstance(identity, ResultId) else None

    def prepared(self, identity):
        """Return the original model canvas owner for a live leaf selection only."""
        node = self.node(identity)
        if node is None or identity.kind not in ('trial', 'observation'):
            return None
        return self.resolve(identity).prepared

    def detection_id(self, index):
        identity = ResultId(self._token, 'detection', index)
        return identity if identity in self._nodes else None

    def geometry_id(self, geometry_index):
        identity = ResultId(self._token, 'geometry', geometry_index)
        return identity if identity in self._nodes else None

    def detection_index(self, identity):
        return self._detection_indices.get(identity) if isinstance(identity, ResultId) else None

    def grid(self, identity):
        if not isinstance(identity, ResultId) or identity not in self._nodes:
            return None
        if identity.kind != 'detection':
            return self.result.grids[identity.index]
        index = self.detection_index(identity)
        if self.result.detections[index].name != 'grid':
            return None
        return next((grid for grid in self.result.grids if grid.detection_index == index), None)


class RecognitionSelection:
    """Owns the current snapshot and selection, independent of any UI widget."""
    def __init__(self):
        self.snapshot = None
        self.selected = None
        self._cell_result = None
        self._selected_cell = None
        self._cell_selection_owner = None
        self.dense_revision = 0
        self.dense_prediction = None
        self.cell_revision = 0
        self.cell_status = 'No cell recognition result.'
        self.numeric_results = {}
        self.numeric_status = 'not_attempted'
        self.numeric_revision = 0
        self.selection_revision = 0

    def current_numeric_result(self, index: int | None, image, pipeline) -> NumericRecognition | None:
        """Geometry-only updates retain the detection objects and their provenance."""
        if self.snapshot is None or index is None or image is None:
            return None
        value = self.numeric_results.get(index)
        if value is None or isinstance(value, NumericFailure):
            return None
        result = self.snapshot.result
        provenance = result.detection_provenance
        if (pipeline.yolo is None or pipeline.numeric is None or provenance is None
                or provenance.model_id != pipeline.yolo_id or value.model_id != pipeline.numeric_id
                or value.source_image is not image or value.source_result.detection_provenance is not provenance
                or not 0 <= index < len(result.detections) or value.detection_index != index
                or value.detection is not result.detections[index]
                or value.detection.name not in ('mine_counter', 'timer')):
            return None
        return value

    def clear_numeric(self):
        self.numeric_results.clear()
        self.numeric_status = 'not_attempted'
        self.numeric_revision += 1

    @property
    def cell_result(self):
        return self._cell_result

    @cell_result.setter
    def cell_result(self, result):
        if result is not self._cell_result:
            self._selected_cell = None
            self._cell_selection_owner = None
        self._cell_result = result

    @property
    def selected_cell(self):
        return self._selected_cell if self._cell_selection_owner is self.cell_result else None

    def select_cell(self, row, column):
        result = self.cell_result
        if (result is None or type(row) is not int or type(column) is not int
                or not 0 <= row < result.board.rows or not 0 <= column < result.board.columns):
            self.clear_selected_cell()
            return False
        self._selected_cell = (row, column)
        self._cell_selection_owner = result
        return True

    def clear_selected_cell(self):
        self._selected_cell = self._cell_selection_owner = None

    def clear_cells(self, status='No cell recognition result.'):
        self.cell_result = None
        self.clear_selected_cell()
        self.cell_revision += 1
        self.cell_status = status

    def clear_dense(self):
        self.dense_prediction = None
        self.dense_revision += 1

    def select(self, identity):
        old_grid = self.grid()
        old_selection = self.selected
        self.selected = identity if self.snapshot is not None and self.snapshot.node(identity) is not None else None
        if self.selected != old_selection:
            self.selection_revision += 1
            self.clear_dense()
        if self.grid() is not old_grid:
            self.clear_cells()
        return self.selected is not None

    def replace(self, result, *, geometry_update=False, fallback_to_first_grid=False):
        self.clear_cells()
        self.clear_dense()
        old = self.snapshot
        if not (geometry_update and old is not None and result is not None
                and old.result.detection_provenance is result.detection_provenance
                and len(old.result.detections) == len(result.detections)
                and all(a is b for a, b in zip(old.result.detections, result.detections))):
            self.clear_numeric()
        old_index = old.detection_index(self.selected) if old is not None else None
        old_detection = old.result.detections[old_index] if old_index is not None else None
        self.snapshot = ResultSnapshot(result) if result is not None else None
        self.selected = None
        if self.snapshot is None:
            return
        if geometry_update and old_detection is not None:
            matches = [i for i, detection in enumerate(result.detections) if detection is old_detection]
            if len(matches) == 1:
                self.selected = self.snapshot.detection_id(matches[0])
        if self.selected is None and fallback_to_first_grid:
            index = next((i for i, detection in enumerate(result.detections) if detection.name == 'grid'), None)
            if index is not None:
                self.selected = self.snapshot.detection_id(index)

    def resolve(self):
        return self.snapshot.resolve(self.selected) if self.snapshot is not None else None

    def detection_index(self):
        return self.snapshot.detection_index(self.selected) if self.snapshot is not None else None

    def detection(self):
        index = self.detection_index()
        return self.snapshot.result.detections[index] if index is not None else None

    def grid(self):
        return self.snapshot.grid(self.selected) if self.snapshot is not None else None
