"""Snapshot-scoped result hierarchy and the shared recognition selection.

IDs use an opaque snapshot token and positional keys, never prediction values.
Every replacement creates a new snapshot: old IDs cannot resolve in it. A geometry
update may transfer selection to the same detection object; geometry-derived
selections fall back to that detection because their underlying data changed.
The hierarchy holds only metadata and references the authoritative result.
"""
from collections.abc import Callable
from dataclasses import dataclass
from uuid import uuid4

from .provenance import matches_loaded_model
from .results import CellRecognition, GeometryResult, NumericFailure, NumericRecognition, RecognitionResult


@dataclass(frozen=True)
class ResultId:
    snapshot: object
    kind: str
    index: int  # Geometry index for geometry-derived nodes.
    subindex: int | None = None  # Trial or unique observation index.


SOLVER_KINDS = ('solver', 'components', 'component')


def solver_id(owner, evidence, kind='solver', index=None):
    return ResultId((owner.snapshot, evidence), kind, owner.index, index)


@dataclass(frozen=True)
class ResultNode:
    id: ResultId
    children: tuple['ResultNode', ...] = ()


class ResultSnapshot:
    """A read-only index over one result; prediction objects are not copied."""
    def __init__(self, result: RecognitionResult, selection=None):
        self.result = result
        self._selection = selection
        self._token = uuid4()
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

    def _derived(self, identity):
        """Resolve optional results from their owner, without a separate store."""
        selection = self._selection
        if (selection is None or selection.snapshot is not self
                or not isinstance(identity, ResultId)):
            return None
        if identity.kind in SOLVER_KINDS:
            owner = self.geometry_id(identity.index)
            evidence = selection.solver_evidence(owner) if owner is not None else None
            if evidence is None or identity != solver_id(owner, evidence, identity.kind, identity.subindex):
                return None
            if identity.kind == 'component':
                partition = evidence.analysis.partition
                if (partition is None or type(identity.subindex) is not int
                        or not 0 <= identity.subindex < len(partition)):
                    return None
            elif identity.subindex is not None:
                return None
            return evidence
        if (identity.snapshot is not self._token
                or identity.subindex is not None):
            return None
        if identity.kind == 'numeric':
            index = identity.index
            if not isinstance(index, int) or not 0 <= index < len(self.result.detections):
                return None
            value = selection.numeric_results.get(index)
            detection = self.result.detections[index]
            if (isinstance(value, (NumericRecognition, NumericFailure))
                    and value.detection is detection and detection.name in ('mine_counter', 'timer')
                    and (not isinstance(value, NumericRecognition) or value.detection_index == index)):
                return value
        elif identity.kind == 'cell':
            geometry = self.geometry_id(identity.index)
            return selection.cell_result_for(geometry) if geometry is not None else None
        return None

    def node(self, identity):
        if not isinstance(identity, ResultId):
            return None
        node = self._nodes.get(identity)
        return node if node is not None else (ResultNode(identity) if self._derived(identity) is not None else None)

    def resolve(self, identity):
        if not isinstance(identity, ResultId):
            return None
        return self._data.get(identity) if identity in self._nodes else self._derived(identity)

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
        if not isinstance(identity, ResultId):
            return None
        index = self._detection_indices.get(identity)
        if index is not None:
            return index
        if self._derived(identity) is None:
            return None
        if identity.kind == 'numeric':
            return identity.index
        if identity.kind == 'cell' or identity.kind in SOLVER_KINDS:
            return self._detection_indices.get(self.geometry_id(identity.index))
        return None

    def id_for_grid(self, grid):
        return next((self.geometry_id(i) for i, candidate in enumerate(self.result.grids) if candidate is grid), None)

    def owning_geometry(self, identity):
        """A detection refers to its first grid. Descendants keep the exact geometry."""
        node = self.node(identity)
        if node is None:
            return None
        if identity.kind == 'detection':
            return node.children[0].id if node.children else None
        if identity.kind == 'numeric':
            return None
        return self.geometry_id(identity.index)

    def grid(self, identity):
        return self.resolve(self.owning_geometry(identity))

    def cell_grid(self, identity):
        """Only an exact, live geometry ID can own a cell result."""
        grid = self.resolve(identity)
        if (grid is None or identity.kind != 'geometry' or identity.index >= len(self.result.grids)
                or self.result.grids[identity.index] is not grid):
            return None
        index = self.detection_index(identity)
        if (index is None or grid.detection_index != index or index >= len(self.result.detections)
                or self.resolve(self.detection_id(index)) is not self.result.detections[index]):
            return None
        return grid


def cell_requirements(image, result, grid, pipeline):
    """The caller resolves grid membership from the snapshot or Run All target."""
    errors = []
    if image is None:
        errors.append('an image')
    if pipeline.cell is None or pipeline.cell_id is None:
        errors.append('a loaded cell model')
    if (grid is None or result is None or not 0 <= grid.detection_index < len(result.detections)
            or result.detections[grid.detection_index].name != 'grid'):
        errors.append('a selected grid with geometry')
    elif grid.accepted_geometry is None:
        errors.append('accepted grid geometry')
    if grid is not None and result is not None and not pipeline.geometry_is_current(result):
        errors.append('current detection and geometry models')
    return errors


def matches_cell(value, image, result, grid, pipeline):
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
    film = getattr(getattr(pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
    return (isinstance(value, CellRecognition) and value.source_image is image
            and value.source_result is result and value.grid is grid and value.model_id == pipeline.cell_id
            and (not film or value.film_surface_context_enabled == pipeline.film_surface_context_enabled)
            and not cell_requirements(image, result, grid, pipeline))


@dataclass(frozen=True, eq=False)
class CellRequest:
    identity: ResultId
    revision: int
    image: object
    result: RecognitionResult
    grid: GeometryResult
    model_ids: tuple


class RecognitionSelection:
    """Owns the current snapshot and selection, independent of any UI widget."""
    def __init__(self, *, current_frame=None):
        self._current_frame = current_frame
        self.solver_result_for = None
        self.snapshot = None
        self.detection_identity = None
        self.geometry_identity = None
        self.selected = None
        # Each grid is either pending, successful, failed (message), or absent.
        self._restored_result = None
        self._restored_cells = {}
        self._restored_numerics = {}
        self._cells: dict[ResultId, CellRecognition | CellRequest | str] = {}
        self._cell_versions: dict[ResultId, int] = {}
        self._current_image = None
        self._pipeline = None
        self.cell_notice = None
        self._selected_cell = None
        self._cell_selection_owner = None
        self._pending_inspected_cell = None
        self.dense_revision = 0
        self.dense_prediction = None
        self.cell_revision = 0
        self.numeric_results = {}
        self.numeric_status = 'not_attempted'
        self.numeric_revision = 0
        self.selection_revision = 0

    @property
    def showing_restored_result(self):
        return self.snapshot is not None and self.snapshot.result is self._restored_result

    def is_restored_cell(self, identity, value):
        return (value is not None and self.showing_restored_result
                and self._restored_cells.get(identity) is value)

    def restore(self, result, cells, numerics, numeric_status):
        self.replace(result)
        self._restored_result = result
        self._cells.update((self.snapshot.id_for_grid(cell.grid), cell) for cell in cells.values())
        self._restored_cells = self._cells.copy()
        self.numeric_results.update(numerics)
        self._restored_numerics = numerics.copy()
        self.numeric_status = numeric_status

    def current_numeric_result(self, index: int | None, image, pipeline=None) -> NumericRecognition | None:
        """Geometry-only updates retain the detection objects and their provenance."""
        pipeline = self._pipeline if pipeline is None else pipeline
        if pipeline is None or self.snapshot is None or index is None or image is None:
            return None
        value = self.numeric_results.get(index)
        if value is None or isinstance(value, NumericFailure):
            return None
        if self._restored_numerics.get(index) is value:
            return value if value.source_image is image else None
        result = self.snapshot.result
        provenance = result.detection_provenance
        evidence = getattr(value, 'evidence', None)
        if (pipeline.yolo is None or pipeline.numeric is None or provenance is None
                or not matches_loaded_model(provenance, pipeline.yolo_id, getattr(pipeline, 'yolo_identity', None))
                or value.model_id != pipeline.numeric_id
                or value.source_image is not image
                or not 0 <= index < len(result.detections) or value.detection_index != index
                or value.detection is not result.detections[index]
                or value.detection.name not in ('mine_counter', 'timer')):
            return None
        if evidence is None:
            if value.source_result.detection_provenance is not provenance:
                return None
        else:
            original = index if result.detection_indices is None else result.detection_indices[index]
            if evidence.detection is not result.detection_result or evidence.original_detection_index != original:
                return None
        return value

    def is_restored_numeric(self, index, value):
        return self._restored_numerics.get(index) is value

    def numeric_model_current(self, evidence):
        pipeline = self._pipeline
        return (pipeline is not None and pipeline.numeric is not None
                and pipeline.numeric_id == evidence.model_id)

    def set_numeric_result(self, index, value):
        self._restored_numerics.pop(index, None)
        self.numeric_results[index] = value

    def clear_numeric(self, *, keep_restored=False):
        if keep_restored:
            for index, value in tuple(self.numeric_results.items()):
                if self._restored_numerics.get(index) is not value:
                    del self.numeric_results[index]
                    self._restored_numerics.pop(index, None)
        else:
            self.numeric_results.clear()
            self._restored_numerics.clear()
        if not self.numeric_results:
            self.numeric_status = 'not_attempted'
        self.numeric_revision += 1

    def solver_evidence(self, owner):
        if self.solver_result_for is None or not isinstance(owner, ResultId) or owner.kind != 'geometry':
            return None
        result = self.solver_result_for(owner)
        if (result is not None and result.evidence is not None
                and result.evidence.cell is result.request.cell_evidence):
            return result.evidence
        return None

    def bind_cell_context(self, current_image: Callable[[], object | None], pipeline):
        """Read live frame and model identities on every publication and lookup."""
        if self._pipeline is not None and self._pipeline is not pipeline:
            self.clear_cells()
        self._current_image = current_image
        self._pipeline = pipeline

    def geometry_id(self) -> ResultId | None:
        return self.snapshot.owning_geometry(self.selected) if self.snapshot is not None else None

    def _eligible(self, identity, value):
        if self.snapshot is None or self._pipeline is None:
            return False
        if self.is_restored_cell(identity, value):
            return value.source_image is self._current_image()
        return matches_cell(value, self._current_image(), self.snapshot.result,
                            self.snapshot.cell_grid(identity), self._pipeline)

    def cell_result_for(self, identity: ResultId | None) -> CellRecognition | None:
        value = self._cells.get(identity) if isinstance(identity, ResultId) else None
        return value if value is not None and self._eligible(identity, value) else None

    @property
    def cell_result(self):
        return self.cell_result_for(self.geometry_id())

    def cell_results(self) -> tuple[tuple[ResultId, CellRecognition], ...]:
        """Eligible (geometry ID, recognition) pairs in screenshot drawing order."""
        return tuple((identity, value) for identity in sorted(self._cells, key=lambda key: key.index)
                     if (value := self.cell_result_for(identity)) is not None)

    def publish_cell_result(self, identity: ResultId, value: CellRecognition) -> bool:
        if not self._eligible(identity, value):
            return False
        if self._current_frame is not None:
            value.publish(self._current_frame())
        if self._cells.get(identity) is not value:
            self.clear_cell_result(identity)
            self._cells[identity] = value
        if self._pending_inspected_cell is not None and identity == self.geometry_id():
            cell = self._pending_inspected_cell
            self._pending_inspected_cell = None
            self.select_cell(*cell)
        return True

    def begin_cells(self) -> CellRequest:
        """Capture a valid target before removing only its prior result."""
        identity = self.geometry_id()
        grid = self.snapshot.cell_grid(identity) if self.snapshot is not None else None
        if grid is None or self._pipeline is None:
            raise ValueError('Select a grid with current geometry')
        image = self._current_image()
        errors = cell_requirements(image, self.snapshot.result, grid, self._pipeline)
        if errors:
            raise ValueError(', '.join(errors))
        self.clear_cell_result(identity)
        self.cell_revision += 1
        request = CellRequest(identity, self.cell_revision, image, self.snapshot.result, grid,
                              self._pipeline.model_ids())
        self._cells[identity] = request
        return request

    def cell_request_is_current(self, request):
        return (request is not None and self._cells.get(request.identity) is request
                and self.cell_revision == request.revision and self._current_image() is request.image
                and self.snapshot.result is request.result and self.snapshot.cell_grid(request.identity) is request.grid
                and self._pipeline.model_ids() == request.model_ids
                and not cell_requirements(request.image, request.result, request.grid, self._pipeline))

    def discard_cell_request(self, request):
        if request is not None and self._cells.get(request.identity) is request:
            self.clear_cell_result(request.identity)
            return True
        return False

    def fail_cells(self, identity, error):
        if self.snapshot is not None and self.snapshot.cell_grid(identity) is not None:
            self.clear_cell_result(identity)
            self._cells[identity] = f'Cell recognition failed: {error}'

    @property
    def cell_status(self):
        identity = self.geometry_id()
        value = self.cell_result_for(identity)
        if value is not None:
            summary = value.summary()
            return f'{summary} · {self.cell_notice}' if self.cell_notice else summary
        if self.cell_notice:
            return self.cell_notice
        if identity is None:
            count = len(self.cell_results())
            if count:
                return f'Cell recognition: {count} recognized grid{"s" if count != 1 else ""}. No grid selected.'
            return 'No cell recognition result.'
        entry = self._cells.get(identity)
        if isinstance(entry, str):
            return entry
        if isinstance(entry, CellRequest) and self.cell_request_is_current(entry):
            return 'Recognizing cells…'
        return 'Selected grid has not been recognized.'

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

    def cell_version(self, identity):
        """Revision of one grid's recognition, including cleared and replaced results."""
        return self._cell_versions.get(identity, 0)

    def clear_cell_result(self, identity):
        if self.snapshot is None or self.snapshot.node(identity) is None or identity.kind != 'geometry':
            return
        was_selected_grid = identity == self.geometry_id()
        self._cells.pop(identity, None)
        self._restored_cells.pop(identity, None)
        self._cell_versions[identity] = self.cell_version(identity) + 1
        if was_selected_grid:
            self.clear_selected_cell()
        self.cell_notice = None

    def clear_cells(self, *, keep_restored=False):
        for identity, value in tuple(self._cells.items()):
            if keep_restored and self._restored_cells.get(identity) is value:
                continue
            del self._cells[identity]
            self._restored_cells.pop(identity, None)
            self._cell_versions[identity] = self.cell_version(identity) + 1
        self._pending_inspected_cell = None
        self.clear_selected_cell()
        self.cell_revision += 1
        self.cell_notice = None

    def clear_dense(self):
        self.dense_prediction = None
        self.dense_revision += 1

    def select(self, identity):
        old_grid = self.geometry_id()
        old_selection = self.selected
        self.selected = identity if self.snapshot is not None and self.snapshot.node(identity) is not None else None
        if self.selected != old_selection:
            self.selection_revision += 1
            self.clear_dense()
            self.cell_notice = None
        if self.geometry_id() != old_grid or (self.selected is not None and self.selected.kind in SOLVER_KINDS):
            self._pending_inspected_cell = None
            self.clear_selected_cell()
        return self.selected is not None

    def replace(self, result, *, geometry_update=False, fallback_to_first_grid=False):
        self._restored_result = None
        self.clear_cells()
        self._cell_versions.clear()
        self.clear_dense()
        old = self.snapshot
        retained_detection = (geometry_update and old is not None and result is not None
                              and result.detection_result is not None
                              and old.result.detection_result is result.detection_result
                              and old.result.detection_indices == result.detection_indices)
        if not retained_detection:
            self.clear_numeric()
            self.detection_identity = object() if result is not None else None
        self.geometry_identity = object() if result is not None else None
        old_index = old.detection_index(self.selected) if old is not None else None
        old_detection = old.result.detections[old_index] if old_index is not None else None
        self.snapshot = ResultSnapshot(result, self) if result is not None else None
        self.selected = None
        if self.snapshot is None:
            return
        if geometry_update and old_detection is not None:
            matches = [i for i, detection in enumerate(result.detections) if detection is old_detection]
            if len(matches) == 1:
                self.selected = self.snapshot.detection_id(matches[0])
        if (self.selected is None and fallback_to_first_grid
                and not (geometry_update and old is not None and old_index is None)):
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
