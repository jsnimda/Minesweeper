"""Versioned storage for the latest accepted Run All evidence."""
from dataclasses import fields
from io import BytesIO
import json
from math import isfinite
import os
from tempfile import NamedTemporaryFile
from types import MappingProxyType
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image
import torch

from cell_recognition.inference import BoardRecognitionResult, InferenceTiming
from cell_recognition.incremental import IncrementalWorkload
from grid_geometry.preprocessing import ImageTransform
from grid_geometry.recognition import (
    adaptive_search, boundary_consensus, boundary_evidence, boundary_planning,
    boundary_recognition, boundary_search, boundary_snap, boundary_validation,
    geometry_result, global_phase, lattice_consensus, observation_planning, phase_evidence,
)
from numeric_recognition.inference import NumericInference
from numeric_recognition.labels import NUM_CLASSES

from ..capture.frame import CaptureProvenance, Frame, FrameMetadata, valid_frame_mapping
from .provenance import DetectionProvenance, GeometryProvenance
from .results import (
    CellModelSettings, CellRecognition, Crop, DesktopMapping, Detection,
    GeometryResult, NumericRecognition, RecognitionResult,
)
from .state import ResultSnapshot


VERSION = 1
# Only these concrete evidence types may be constructed from the manifest.
_TYPES = {cls.__name__: cls for cls in (
    Frame, FrameMetadata, CaptureProvenance, DesktopMapping, Crop, Detection, ImageTransform,
    GeometryResult, DetectionProvenance, GeometryProvenance, CellModelSettings,
    BoardRecognitionResult, InferenceTiming, IncrementalWorkload, NumericInference,
    adaptive_search.SourceLattice, adaptive_search.PreliminaryPhaseObservation,
    adaptive_search.SearchTrial, adaptive_search.SearchResult,
    boundary_consensus.BoundaryVote, boundary_consensus.SideConsensus,
    boundary_consensus.BoundaryRectangle, boundary_consensus.BoundaryConsensusResult,
    boundary_evidence.BoundaryLatticeEvidence, boundary_planning.BoundaryTilePlan,
    boundary_recognition.BoundaryAdaptiveResult, boundary_search.BoundarySearchObservation,
    boundary_search.BoundarySearchAttempt, boundary_search.BoundarySearchChain,
    boundary_search.BoundarySearchResult, boundary_snap.BoundaryPeak,
    boundary_snap.SnappedBoundary, boundary_validation.BoundaryValidationResult,
    geometry_result.GlobalGeometry, global_phase.PhaseObservation,
    global_phase.CombinedPhaseSignal, global_phase.PhaseAxisCheck, global_phase.GlobalPhaseResult,
    lattice_consensus.LatticeConsensus, observation_planning.PreparedTile,
    observation_planning.PreparedObservations, phase_evidence.PhaseProjection,
    phase_evidence.CompactPrediction,
)}


def _fields(cls):
    return {field.name for field in fields(cls) if field.init}


class _Writer:
    def __init__(self, archive):
        self.archive = archive
        self.objects = []
        self.references = {}

    def encode(self, value):
        cls = type(value)
        if value is None or cls in (bool, int, float, str):
            return value
        if cls in (list, tuple):
            return [cls.__name__, [self.encode(item) for item in value]]
        if cls in (dict, MappingProxyType):
            return ['mapping', [[self.encode(key), self.encode(item)] for key, item in value.items()]]
        if id(value) in self.references:
            return ['ref', self.references[id(value)]]
        index = len(self.objects)
        self.references[id(value)] = index
        self.objects.append(None)
        if cls is np.ndarray or isinstance(value, (np.generic, torch.Tensor)):
            kind = 'array' if cls is np.ndarray else 'tensor' if isinstance(value, torch.Tensor) else 'scalar'
            if kind == 'tensor':
                value = value.detach().cpu().numpy()
            with self.archive.open(f'{index}.npy', 'w', force_zip64=True) as target:
                np.save(target, value, allow_pickle=False)
            entry = [kind]
        elif isinstance(value, Image.Image):
            with self.archive.open(f'{index}.png', 'w') as target:
                value.save(target, format='PNG')
            entry = ['image', value.mode, list(value.size)]
        elif _TYPES.get(cls.__name__) is cls:
            entry = [cls.__name__, {name: self.encode(getattr(value, name)) for name in sorted(_fields(cls))}]
        else:
            raise ValueError(f'Unsupported Run All evidence type {cls.__name__}')
        self.objects[index] = entry
        return ['ref', index]


class _Reader:
    def __init__(self, archive, objects):
        self.archive = archive
        self.objects = objects
        self.decoded = {}
        self.pending = set()

    def decode(self, value):
        if value is None or type(value) in (bool, int, float, str):
            return value
        kind, data = value
        if kind == 'ref':
            return self.reference(data)
        if kind == 'list':
            return [self.decode(item) for item in data]
        if kind == 'tuple':
            return tuple(self.decode(item) for item in data)
        if kind == 'mapping':
            return {self.decode(key): self.decode(item) for key, item in data}
        raise ValueError('Unknown Run All manifest value')

    def reference(self, index):
        if type(index) is not int or not 0 <= index < len(self.objects) or index in self.pending:
            raise ValueError('Invalid Run All evidence reference')
        if index not in self.decoded:
            self.pending.add(index)
            self.decoded[index] = self._read(index)
            self.pending.remove(index)
        return self.decoded[index]

    def _read(self, index):
        kind, *data = self.objects[index]
        if kind in ('array', 'tensor', 'scalar') and not data:
            with self.archive.open(f'{index}.npy') as source:
                value = np.load(source, allow_pickle=False)
                if type(value) is not np.ndarray or source.read(1):
                    raise ValueError('Invalid Run All numerical payload')
            if kind == 'tensor':
                return torch.from_numpy(value)
            if kind == 'scalar':
                if value.ndim != 0:
                    raise ValueError('Invalid Run All scalar shape')
                return value[()]
            return value.copy(order='K') if not value.flags.owndata else value
        if kind == 'image':
            mode, size = data
            with Image.open(BytesIO(self.archive.read(f'{index}.png')), formats=['PNG']) as image:
                if image.mode != mode or list(image.size) != size:
                    raise ValueError('Run All image metadata does not match payload')
                return image.copy()
        cls = _TYPES.get(kind)
        values, = data
        if cls is CaptureProvenance and set(values) == _fields(cls) - {'reuse_mss'}:
            values = {**values, 'reuse_mss': False}
        if cls is None or set(values) != _fields(cls):
            raise ValueError(f'Invalid Run All evidence fields for {kind}')
        return cls(**{key: self.decode(value) for key, value in values.items()})


def _recognition_fields(cls, *excluded):
    return {field.name for field in fields(cls) if field.init} - {'execution_trace', *excluded}


_CELL_FIELDS = _recognition_fields(CellRecognition, 'source_image', 'source_result', 'grid')
_NUMERIC_FIELDS = _recognition_fields(NumericRecognition, 'source_image', 'source_result', 'detection', 'detection_index')


def _values(value, names):
    return {name: getattr(value, name) for name in sorted(names)}


def _write(archive, frame, result, cells, numerics, numeric_status):
    writer = _Writer(archive)
    evidence = result.geometry_evidence
    detection = result.detection_result
    if (detection is None or detection.source is not frame or result.carried_geometry
            or result.detection_indices is not None or result.geometry_indices is not None
            or (evidence is not None and (evidence.source is not frame or evidence.detection is not detection
                                         or evidence.grids is not result.grids))):
        raise ValueError('Expected original Run All detection and geometry bindings')
    for index, value in cells.items():
        association = value.evidence
        if (association is None or association.source is not frame or association.geometry is not evidence
                or association.grid is not value.grid or association.original_detection_index != index):
            raise ValueError('Expected published Run All cell evidence')
    for index, value in numerics.items():
        association = value.evidence
        if (association is None or association.source is not frame or association.detection is not detection
                or association.original_detection_index != index):
            raise ValueError('Expected published Run All numeric evidence')
    root = dict(
        frame=frame, detections=detection.detections, grids=result.grids,
        detection_provenance=detection.provenance, geometry_provenance=result.geometry_provenance,
        geometry_published=evidence is not None, cell_status=result.job_cell_status,
        numeric_status=numeric_status,
        cells={index: _values(value, _CELL_FIELDS) for index, value in cells.items()},
        numerics={index: _values(value, _NUMERIC_FIELDS) for index, value in numerics.items()},
    )
    root = writer.encode(root)
    archive.writestr('manifest.json', json.dumps(dict(version=VERSION, root=root, objects=writer.objects)))


def _validate_compact(compact):
    if compact is None:
        return
    if type(compact) is not boundary_recognition.BoundaryAdaptiveResult:
        raise ValueError('Invalid stored compact geometry')
    search = compact.search
    if search.selected_trial_index is not None and not 0 <= search.selected_trial_index < len(search.trials):
        raise ValueError('Invalid stored preliminary trial index')

    def validate_tile(tile, prediction=None):
        if (type(tile) is not observation_planning.PreparedTile or tile.image.mode != 'RGB'
                or tile.known_mask.dtype != np.bool_ or tile.known_mask.shape != tile.image.size[::-1]
                or type(tile.crop_transform) is not ImageTransform):
            raise ValueError('Invalid stored prepared geometry tile')
        if prediction is not None:
            phase_evidence.validate_compact_prediction(prediction, tile.known_mask.shape)

    for trial in search.trials:
        validate_tile(trial.prepared, trial.observation.compact_prediction)
    if compact.plan is not None:
        for tile in compact.plan.prepared.tiles:
            validate_tile(tile)
    boundary = compact.boundary_search
    if boundary is not None:
        count = len(boundary.observations)
        indices = (*boundary.initial_indices, *(chain.initial_index for chain in boundary.chains),
                   *(attempt.observation_index for chain in boundary.chains for attempt in chain.attempts))
        if any(type(index) is not int or not 0 <= index < count for index in indices):
            raise ValueError('Invalid stored boundary observation index')
        for observation in boundary.observations:
            validate_tile(observation.prepared, observation.compact_prediction)
    if compact.accepted and compact.candidate_geometry is None:
        raise ValueError('Accepted stored geometry has no candidate')


def _validate_board(board, grid):
    if type(board) is not BoardRecognitionResult:
        raise ValueError('Invalid stored cell board')
    x, y = grid.accepted_geometry
    shape = (len(y) - 1, len(x) - 1)
    if (not np.array_equal(board.x_edges, x) or not np.array_equal(board.y_edges, y)
            or board.extraction_valid.shape != shape or board.extraction_valid.dtype != np.bool_
            or board.source_rectangles.shape != (*shape, 4)
            or board.cell_images.ndim != 5 or board.cell_images.shape[:2] != shape
            or board.cell_images.shape[-1] != 3 or board.cell_images.dtype != np.uint8
            or board.visible_predictions.shape != shape):
        raise ValueError('Stored cell board does not match its grid')
    from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

    for head, classes in (('visible', VISIBLE_CLASSES), ('surface', SURFACE_CLASSES), ('content', CONTENT_CLASSES)):
        for suffix in ('probabilities', 'logits'):
            array = getattr(board, f'{head}_{suffix}')
            if array is None and (head, suffix) != ('visible', 'probabilities'):
                continue
            if not isinstance(array, np.ndarray) or array.shape != (*shape, len(classes)):
                raise ValueError('Invalid stored cell head dimensions')
    for mass in (board.valid_mass, board.invalid_mass):
        if mass is not None and mass.shape != shape:
            raise ValueError('Invalid stored cell mass dimensions')


def _restore(root, rebind_frame):
    expected = {'frame', 'detections', 'grids', 'detection_provenance', 'geometry_provenance',
                'geometry_published', 'cell_status', 'numeric_status', 'cells', 'numerics'}
    if set(root) != expected:
        raise ValueError('Incomplete Run All manifest')
    frame = root['frame']
    detections, grids = root['detections'], root['grids']
    if (type(frame) is not Frame or not all(frame.size)
            or (frame.mapping is not None and not valid_frame_mapping(frame))
            or (frame.metadata is not None and type(frame.metadata) is not FrameMetadata)
            or (frame.capture is not None and type(frame.capture) is not CaptureProvenance)
            or type(detections) is not tuple or any(
                type(value) is not Detection or not isinstance(value.name, str) or len(value.box) != 4
                or not all(isfinite(component) for component in (*value.box, value.confidence))
                for value in detections)
            or any(type(grid) is not GeometryResult for grid in grids)):
        raise ValueError('Invalid Run All source or upstream evidence')
    if not isinstance(root['geometry_published'], bool) or (grids and not root['geometry_published']):
        raise ValueError('Invalid Run All geometry publication')
    frame = rebind_frame(frame)
    by_detection = {}
    for grid in grids:
        index = grid.detection_index
        if (type(index) is not int or not 0 <= index < len(detections) or index in by_detection
                or detections[index].name != 'grid' or type(grid.crop) is not Crop):
            raise ValueError('Invalid stored geometry detection binding')
        _validate_compact(grid.compact_result)
        edges = grid.candidate_edges
        if edges is not None and any(
                edge.ndim != 1 or len(edge) < 2 or not np.isfinite(edge).all()
                or not (edge[1:] > edge[:-1]).all() for edge in edges):
            raise ValueError('Invalid stored lattice edges')
        by_detection[index] = grid
    result = RecognitionResult(detections, grids, detection_provenance=root['detection_provenance'],
                               geometry_provenance=root['geometry_provenance'],
                               job_scope='all', job_cell_status=root['cell_status'])
    for provenance, expected_type in ((result.detection_provenance, DetectionProvenance),
                                      (result.geometry_provenance, GeometryProvenance)):
        if provenance is not None:
            if type(provenance) is not expected_type:
                raise ValueError('Invalid stored model provenance')
            object.__setattr__(provenance, 'restored', True)
    result.publish_detection(frame)
    if root['geometry_published']:
        result.publish_geometry(frame, completed=True)
    cells, numerics = {}, {}
    eligible = {index for index, grid in by_detection.items() if grid.accepted_geometry is not None}
    status, numeric_status = root['cell_status'], root['numeric_status']
    numeric_indices = {index for index, detection in enumerate(detections)
                       if detection.name in ('timer', 'mine_counter')}
    if (status not in ('completed', 'no_geometry')
            or (status == 'no_geometry' and eligible) or (status == 'completed' and not eligible)
            or set(root['cells']) != (eligible if status == 'completed' else set())
            or numeric_status not in ('completed', 'no_model', 'not_attempted')
            or (numeric_indices and numeric_status != 'completed')
            or set(root['numerics']) != numeric_indices):
        raise ValueError('Incomplete Run All cell or numeric evidence')
    for index, values in root['cells'].items():
        if type(index) is not int or set(values) != _CELL_FIELDS:
            raise ValueError('Invalid stored cell evidence')
        grid = by_detection[index]
        _validate_board(values['board'], grid)
        cell = CellRecognition(source_image=frame.image, source_result=result, grid=grid, **values)
        cell.publish(frame)
        cells[index] = cell
    for index, values in root['numerics'].items():
        if type(index) is not int or set(values) != _NUMERIC_FIELDS:
            raise ValueError('Invalid stored numeric evidence')
        inference = values['inference']
        crop = values['crop_image']
        if (type(inference) is not NumericInference or type(values['crop']) is not Crop
                or not isinstance(crop, Image.Image) or crop.mode != 'RGB' or crop.size != inference.original_size
                or inference.input_image.mode != 'RGB' or inference.input_image.size != inference.input_size
                or not isinstance(inference.frame_logits, torch.Tensor)
                or not inference.frame_logits.is_floating_point()
                or inference.frame_logits.shape != (inference.input_size[0], NUM_CLASSES)
                or len(inference.frame_path) != inference.input_size[0]
                or any(type(token) is not int or not 0 <= token < NUM_CLASSES for token in inference.frame_path)):
            raise ValueError('Invalid stored numeric prediction')
        numeric = NumericRecognition(source_image=frame.image, source_result=result, detection_index=index,
                                     detection=detections[index], **values)
        numeric.publish(frame)
        numerics[index] = numeric
    # Validate the derived Explorer index before any Live state changes.
    ResultSnapshot(result)
    return frame, result, cells, numerics, numeric_status


def load_run_all(path, *, rebind_frame=lambda frame: frame):
    try:
        source = path.open('rb')
    except FileNotFoundError:
        return None
    with source, ZipFile(source) as archive:
        manifest = json.loads(archive.read('manifest.json'))
        if type(manifest['version']) is not int or manifest['version'] != VERSION:
            raise ValueError('Unsupported Run All storage version')
        reader = _Reader(archive, manifest['objects'])
        root = reader.decode(manifest['root'])
        if len(reader.decoded) != len(reader.objects):
            raise ValueError('Unreferenced Run All evidence')
        return _restore(root, rebind_frame)


def save_run_all(path, frame, result, cells, numerics, numeric_status):
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as target:
            temporary = type(path)(target.name)
            with ZipFile(target, 'w', compression=ZIP_DEFLATED, compresslevel=3) as archive:
                _write(archive, frame, result, cells, numerics, numeric_status)
            target.flush()
            os.fsync(target.fileno())
        load_run_all(temporary)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
