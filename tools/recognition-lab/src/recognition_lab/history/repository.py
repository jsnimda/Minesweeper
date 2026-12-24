"""Single-writer in-memory history, independent of live application state."""
from copy import deepcopy
from dataclasses import dataclass, fields, is_dataclass
from datetime import date, datetime, timedelta
from enum import Enum


import numpy as np

from ..capture.frame import Frame
from ..execution import ArtifactReference, ExecutionStore
from ..execution.model import WorkflowResultLink
from ..recognition.results import CellEvidence, DetectionResult, GeometryEvidence, NumericEvidence
from .images import ImageStorage, StoredImage


def _validate_payload(value, seen=None):
    """Accept only ordinary copyable value graphs, not opaque live objects."""
    if value is None or type(value) in (bool, int, float, str, bytes, date, datetime, timedelta) or isinstance(value, Enum):
        return
    seen = set() if seen is None else seen
    if id(value) in seen:
        return
    seen.add(id(value))
    if type(value) is np.ndarray:
        if value.dtype.hasobject:
            raise TypeError('Object arrays are unsupported payloads')
        return
    if type(value) in (list, tuple, set, frozenset):
        for item in value:
            _validate_payload(item, seen)
    elif type(value) is dict:
        for key, item in value.items():
            _validate_payload(key, seen)
            _validate_payload(item, seen)
    elif is_dataclass(value) and not isinstance(value, type) and not hasattr(type(value), '__deepcopy__'):
        for field in fields(value):
            _validate_payload(getattr(value, field.name), seen)
    else:
        raise TypeError(f'Unsupported payload value: {type(value).__name__}')


@dataclass(frozen=True)
class GeometryBinding:
    source_id: str
    display_id: str
    detection_id: str | None
    grid_indices: tuple[int, ...] | None
    detection_indices: tuple[int, ...] | None


class HistoryRepository:
    """Own a store and independent payload snapshots for one application session.

    Callers may use store to create contexts, work and relationships. Register
    payloads through this repository. Source frames and published recognition evidence are shared. Generic object payloads are returned as independent copies. A new
    context and initial artifacts can represent retained live state after clear.
    The repository is single-writer and does not manage live state. An injected
    store is exclusively bound to this repository; either public clear method
    clears its records and payloads together.
    """
    def __init__(self, *, store: ExecutionStore | None = None, images: ImageStorage | None = None):
        self._store = store if store is not None else ExecutionStore()
        self.images = images if images is not None else ImageStorage()
        self._payloads = {}
        self._store._claim_history_payloads(self._payloads)
        try:
            self.session = self._store.create_session()
        except Exception:
            self._store._history_payloads = None
            raise

    @property
    def store(self) -> ExecutionStore:
        """The exclusively bound store, available for record creation and queries."""
        return self._store

    def _reference(self, artifact_id: str) -> ArtifactReference:
        reference = self.store.get(artifact_id)
        if not isinstance(reference, ArtifactReference):
            raise ValueError('Expected an artifact reference')
        return reference

    def register_payload(self, artifact_id: str, payload: object) -> None:
        """Copy non-image domain data; raise if copying fails, without storing it.

        Supports ordinary dataclasses, value containers, scalars and numeric NumPy
        arrays. Opaque objects and custom deepcopy implementations are rejected.
        Image arrays should use register_image.
        """
        self._reference(artifact_id)
        if artifact_id in self._payloads:
            raise ValueError('Artifact already has a payload')
        _validate_payload(payload)
        snapshot = deepcopy(payload)
        self._payloads[artifact_id] = ('object', snapshot)

    def register_image(self, artifact_id: str, image) -> None:
        self._reference(artifact_id)
        if artifact_id in self._payloads:
            raise ValueError('Artifact already has a payload')
        payload = self.images.encode(image)
        self._payloads[artifact_id] = ('image', payload)

    def has_payload(self, artifact_id: str) -> bool:
        """Check availability without copying or decoding the payload."""
        return artifact_id in self._payloads

    def payload(self, artifact_id: str):
        self._reference(artifact_id)
        kind, payload = self._payloads[artifact_id]
        if kind == 'source':
            return payload.image
        if kind in ('detection', 'geometry', 'cells', 'numeric'):
            return payload[0]
        return self.images.decode(payload) if kind == 'image' else deepcopy(payload)

    def source(self, artifact_id: str) -> Frame | None:
        """Resolve a shared acquisition, if this artifact carries one."""
        self._reference(artifact_id)
        kind, payload = self._payloads.get(artifact_id, (None, None))
        return payload if kind == 'source' else None

    def image_dimensions(self, artifact_id: str):
        """Return stored dimensions without decoding image pixels."""
        kind, image = self._payloads.get(artifact_id, (None, None))
        if kind == 'source':
            return image.size
        return (image.width, image.height) if kind == 'image' else None

    def image_format(self, artifact_id: str):
        self._reference(artifact_id)
        kind, payload = self._payloads[artifact_id]
        if kind != 'image' or not isinstance(payload, StoredImage):
            raise ValueError('Artifact is not an image')
        return payload.format

    def record_result_payload(self, context_id: str, artifact_type: str, payload, *, producer_id: str | None = None):
        """Prepare an independent snapshot before publishing its artifact reference."""
        _validate_payload(payload)
        snapshot = deepcopy(payload)
        reference = self.store.create_artifact(context_id, artifact_type, producer_id=producer_id)
        self._payloads[reference.id] = ('object', snapshot)
        return reference

    def record_cells(self, evidence: CellEvidence, source_id, *, detection_id=None,
                     geometry_id=None, producer_id=None):
        source = self._reference(source_id)
        if not isinstance(evidence, CellEvidence) or self.source(source_id) is not evidence.source:
            raise ValueError('Cell evidence belongs to another acquisition')
        for identity, expected in ((detection_id, evidence.geometry.detection),
                                   (geometry_id, evidence.geometry)):
            if identity is not None and (self._reference(identity).input_context_id != source.input_context_id
                                         or self.payload(identity) is not expected):
                raise ValueError('Cell evidence belongs to different upstream recognition')
        reference = self.store.create_artifact(source.input_context_id, 'recognition_cells', producer_id=producer_id)
        self._payloads[reference.id] = ('cells', (evidence, (source_id, detection_id, geometry_id)))
        return reference

    def cell_sources(self, artifact_id):
        kind, payload = self._payloads.get(artifact_id, (None, None))
        return payload[1] if kind == 'cells' else None

    def record_numeric(self, evidence: NumericEvidence, source_id, detection_id, *, producer_id=None):
        source = self._reference(source_id)
        detection = self._reference(detection_id)
        if (self.source(source_id) is not evidence.source
                or detection.input_context_id != source.input_context_id
                or self.payload(detection_id) is not evidence.detection):
            raise ValueError('Numeric evidence belongs to different upstream recognition')
        reference = self.store.create_artifact(source.input_context_id, 'recognition_numeric',
                                               producer_id=producer_id)
        self._payloads[reference.id] = ('numeric', (evidence, (source_id, detection_id)))
        return reference

    def numeric_sources(self, artifact_id):
        kind, payload = self._payloads.get(artifact_id, (None, None))
        return payload[1] if kind == 'numeric' else None

    def record_detection(self, source_id: str, result: DetectionResult, *, producer_id=None):
        source = self._reference(source_id)
        if (source.artifact_type not in ('image', 'gameplay_recapture')
                or result.source is None or self.source(source_id) is not result.source):
            raise ValueError('Detection belongs to another acquisition')
        reference = self.store.create_artifact(source.input_context_id, 'recognition_detection',
                                               producer_id=producer_id)
        self._payloads[reference.id] = ('detection', (result, source_id))
        return reference

    def record_geometry(self, evidence: GeometryEvidence, binding: GeometryBinding, *, producer_id=None):
        source = self._reference(binding.source_id)
        display = self._reference(binding.display_id)
        if (self.source(source.id) is not evidence.source or self.source(display.id) is None
                or source.input_context_id != display.input_context_id):
            raise ValueError('Geometry belongs to another acquisition')
        if binding.detection_id is not None:
            detection = self._reference(binding.detection_id)
            if detection.input_context_id != source.input_context_id or self.payload(detection.id) is not evidence.detection:
                raise ValueError('Geometry belongs to another detection result')
        if binding.grid_indices is None:
            if source != display or binding.detection_indices != evidence.detection_indices:
                raise ValueError('Geometry needs an explicit carried binding')
        elif (len(binding.grid_indices) != 1 or binding.detection_indices is None
              or len(binding.detection_indices) != 1):
            raise ValueError('Carried geometry requires one selected grid')
        else:
            index, = binding.grid_indices
            if not 0 <= index < len(evidence.grids):
                raise ValueError('Invalid carried grid index')
            original = evidence.grids[index].detection_index
            if evidence.detection_indices is not None:
                original = evidence.detection_indices[original]
            if binding.detection_indices != (original,):
                raise ValueError('Carried grid does not match its detection')
        reference = self.store.create_artifact(source.input_context_id, 'recognition_geometry', producer_id=producer_id)
        self._payloads[reference.id] = ('geometry', (evidence, binding))
        return reference

    def geometry_binding(self, artifact_id):
        kind, payload = self._payloads.get(artifact_id, (None, None))
        return payload[1] if kind == 'geometry' else None

    def detection_source(self, artifact_id):
        kind, payload = self._payloads.get(artifact_id, (None, None))
        return payload[1] if kind == 'detection' else None

    def record_image_observation(self, context_id: str, image, *, artifact_type='image', producer_id=None):
        """Store an observation in an existing context.

        Encoding precedes reference creation so encoding failure leaves no
        artifact. This does not invent a capture operation.
        """
        encoded = self.images.encode(image)
        reference = self.store.create_artifact(context_id, artifact_type, producer_id=producer_id)
        self._payloads[reference.id] = ('image', encoded)
        return reference

    def record_source_observation(self, context_id: str, source: Frame, *,
                                  artifact_type='image', producer_id=None):
        reference = self.store.create_artifact(context_id, artifact_type, producer_id=producer_id)
        self._payloads[reference.id] = ('source', source)
        return reference

    def record_source_acquisition(self, *, source_type: str, source_description: str,
                                  source: Frame, metadata: dict):
        return self._record_acquisition(source_type, source_description, ('source', source), metadata)

    def record_acquisition(self, *, source_type: str, source_description: str, image, metadata: dict):
        return self._record_acquisition(source_type, source_description, ('image', self.images.encode(image)), metadata)

    def _record_acquisition(self, source_type, source_description, image_payload, metadata):
        """Prepare payloads first, then register a context and two initial artifacts."""
        _validate_payload(metadata)
        copied_metadata = deepcopy(metadata)
        context, (image_ref, metadata_ref) = self.store.create_input_context_with_initial_artifacts(
            self.session.id, source_type=source_type, source_description=source_description,
            artifact_types=('image', 'acquisition_metadata'))
        self._payloads[image_ref.id] = image_payload
        self._payloads[metadata_ref.id] = ('object', copied_metadata)
        return context

    def link_result(self, execution_id, *, role='default', disposition, source_id=None, artifacts=()):
        """Bind existing evidence. Reference availability is queried through has_payload."""
        link = WorkflowResultLink(role, disposition, source_id, tuple(dict.fromkeys(artifacts)))
        self.store.link_workflow_result(execution_id, link)

    def clear(self) -> None:
        """Release history ownership after validating no work is running."""
        self.store.clear_history()
