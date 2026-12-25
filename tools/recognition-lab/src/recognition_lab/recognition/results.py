"""Recognition data and coordinate transforms, independent of the GUI."""
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from .geometry_ownership import lock_arrays, lock_mapping, seal_compact
from .provenance import DetectionProvenance, GeometryProvenance
from .trace import ExecutionTrace

if TYPE_CHECKING:
    from cell_recognition.inference import BoardRecognitionResult

    from ..capture.frame import Frame
    from .mine_count import GlobalMineCount


@dataclass(frozen=True)
class DesktopMapping:
    origin_x: float
    origin_y: float
    logical_width: float
    logical_height: float
    pixel_width: int
    pixel_height: int

    def to_desktop(self, x, y):
        return (self.origin_x + x * self.logical_width / self.pixel_width,
                self.origin_y + y * self.logical_height / self.pixel_height)


@dataclass(frozen=True)
class Crop:
    box: tuple[int, int, int, int]
    clipped: bool


@dataclass(frozen=True)
class Detection:
    name: str
    confidence: float
    box: tuple[float, float, float, float]
    class_id: int | None = None

    def __post_init__(self):
        object.__setattr__(self, 'box', tuple(self.box))


@dataclass(frozen=True, eq=False)
class DetectionResult:
    """One ordered inference result on its producing acquisition."""
    detections: tuple[Detection, ...]
    provenance: DetectionProvenance | None = None
    source: "Frame | None" = None

    def __post_init__(self):
        object.__setattr__(self, 'detections', tuple(self.detections))


@dataclass
class GeometryResult:
    detection_index: int
    crop: Crop
    compact_result: object | None
    timings: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

    _published = False

    def __setattr__(self, name, value):
        if self._published:
            raise AttributeError('Published grid evidence is immutable')
        super().__setattr__(name, value)

    def __delattr__(self, name):
        if self._published:
            raise AttributeError('Published grid evidence is immutable')
        super().__delattr__(name)

    def publish(self):
        if not self._published:
            if self.compact_result is not None:
                seal_compact(self.compact_result)
            lock_mapping(self, 'timings')
            lock_mapping(self, 'diagnostics')
            self._published = True
        return self

    @property
    def candidate_edges(self):
        """The shared recognizer's screenshot-coordinate candidate, even if rejected."""
        geometry = None if self.compact_result is None else self.compact_result.candidate_geometry
        return None if geometry is None else (geometry.x_edges, geometry.y_edges)

    @property
    def accepted_geometry(self):
        """Screenshot-coordinate edges only when complete validation passed."""
        if self.compact_result is None or not self.compact_result.accepted:
            return None
        return self.candidate_edges


@dataclass(frozen=True, eq=False)
class GeometryEvidence:
    """Compact inference output and the exact inputs that produced it."""
    source: "Frame"
    detection: DetectionResult
    grids: tuple[GeometryResult, ...]
    detection_indices: tuple[int, ...] | None
    provenance: GeometryProvenance | None


@dataclass
class RecognitionResult:
    detections: list[Detection] | tuple[Detection, ...] = field(default_factory=list)
    grids: list[GeometryResult] | tuple[GeometryResult, ...] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    detection_provenance: DetectionProvenance | None = None
    geometry_provenance: GeometryProvenance | None = None
    job_scope: str | None = None
    job_cell_status: str | None = None
    run_performance: object | None = None
    execution_trace: ExecutionTrace | None = None
    detection_trace: ExecutionTrace | None = None
    carried_geometry: bool = False

    detection_indices: tuple[int, ...] | None = field(default=None, init=False, repr=False, compare=False)
    detection_result: DetectionResult | None = field(default=None, init=False, repr=False, compare=False)

    geometry_evidence: GeometryEvidence | None = field(default=None, init=False, repr=False, compare=False)
    geometry_indices: tuple[int, ...] | None = field(default=None, init=False, repr=False, compare=False)

    carried_mine_count: "GlobalMineCount | None" = field(default=None, init=False, repr=False, compare=False)
    carried_frame: "Frame | None" = field(default=None, init=False, repr=False, compare=False)

    def publish_geometry(self, source: "Frame", *, completed=False):
        if self.geometry_evidence is not None:
            if (self.carried_frame or self.geometry_evidence.source) is not source:
                raise ValueError('Geometry belongs to another acquisition')
        elif completed or self.grids or self.geometry_provenance is not None:
            detection = self.publish_detection(source)
            self.grids = tuple(grid.publish() for grid in self.grids)
            self.geometry_evidence = GeometryEvidence(
                source, detection, self.grids, self.detection_indices, self.geometry_provenance)
        return self.geometry_evidence

    def carry_geometry(self, previous, grid, source, display, *, mine_count=None):
        evidence = previous.publish_geometry(source)
        index = next(i for i, value in enumerate(previous.grids) if value is grid)
        self.geometry_indices = (index if previous.geometry_indices is None else previous.geometry_indices[index],)
        self.grids = tuple(value.publish() for value in self.grids)
        if (mine_count is not None and mine_count.total is not None
                and mine_count.original_cell.geometry is evidence
                and mine_count.original_cell.geometry_index == self.geometry_indices[0]):
            self.carried_mine_count = replace(mine_count, carried=True)
        self.carried_frame = display
        self.geometry_evidence = evidence
        return self

    def _check_evidence_write(self, name):
        if (name in ('grids', 'geometry_evidence', 'geometry_indices', 'geometry_provenance', 'carried_frame', 'carried_mine_count')
                and self.geometry_evidence is not None):
            raise AttributeError('Published geometry evidence is immutable')
        if (name in ('detections', 'detection_provenance', 'detection_result', 'detection_indices')
                and self.detection_result is not None):
            raise AttributeError('Published detection evidence is immutable')

    def __setattr__(self, name, value):
        self._check_evidence_write(name)
        super().__setattr__(name, value)

    def __delattr__(self, name):
        self._check_evidence_write(name)
        super().__delattr__(name)

    def publish_detection(self, source: "Frame") -> DetectionResult:
        """Bind the worker's ordered predictions before exposing the result."""
        if self.detection_result is None:
            self.reuse_detection(DetectionResult(tuple(self.detections), self.detection_provenance, source))
        elif self.detection_result.source is not source and self.detection_indices is None:
            raise ValueError('Detection belongs to another acquisition')
        return self.detection_result

    def reuse_detection(self, detection: DetectionResult | None, indices: tuple[int, ...] | None = None):
        """Attach existing evidence, with a local index mapping for gameplay continuation."""
        if detection is not None:
            self.detection_indices = None if indices is None else tuple(indices)
            self.detections = (detection.detections if self.detection_indices is None else
                               tuple(detection.detections[index] for index in self.detection_indices))
            self.detection_provenance = detection.provenance
            self.detection_result = detection
        return self

    def carry_detection(self, previous, index):
        indices = previous.detection_indices
        return self.reuse_detection(previous.detection_result, (index if indices is None else indices[index],))

    def cell_target(self) -> GeometryResult | None:
        """Run All attempts the first accepted grid in detection order."""
        grids = (grid for grid in self.grids
                 if 0 <= grid.detection_index < len(self.detections)
                 and self.detections[grid.detection_index].name == 'grid'
                 and grid.accepted_geometry is not None)
        return min(grids, key=lambda grid: grid.detection_index, default=None)

    def detection_timings(self):
        """Carry only upstream detection timings into a new geometry job."""
        return {key: value for key, value in self.timings.items()
                if key == "YOLO wall ms" or key.startswith("YOLO reported ")}


@dataclass(frozen=True)
class StagePerformance:
    status: str
    duration_ms: float | None


@dataclass(frozen=True)
class NumericAttemptPerformance:
    detection_index: int
    component: str
    status: str
    duration_ms: float
    inference_ms: float | None = None
    crop_size: tuple[int, int] | None = None
    input_size: tuple[int, int] | None = None
    execution_device: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class RunPerformance:
    """One Run All job; times are inclusive wall intervals on the worker."""
    total_ms: float
    detection: StagePerformance
    geometry: StagePerformance
    numeric: StagePerformance
    cell: StagePerformance
    numeric_eligible: int
    numeric_attempts: tuple[NumericAttemptPerformance, ...]
    screenshot_size: tuple[int, int] | None
    model_ids: tuple
    model_paths: tuple
    model_hashes: tuple
    cell_count: int | None = None
    cell_valid: int | None = None
    cell_device: str | None = None
    cell_input_size: tuple[int, int] | None = None
    cell_attempts: tuple = ()


@dataclass(frozen=True)
class CellModelSettings:
    architecture: str
    extraction_implementation: str
    preprocessing: tuple[tuple[str, str | int], ...]
    checkpoint_epoch: int | None


@dataclass(frozen=True, eq=False)
class CellEvidence:
    """Original full-board output and its extraction inputs.

    Arrays transfer to borrowed-read ownership. Consumers making changes must
    take working copies. NumPy flags guard ordinary writes, including through
    newly derived cell image views.
    """
    board: "BoardRecognitionResult"
    source: "Frame"
    geometry: GeometryEvidence
    grid: GeometryResult
    geometry_index: int
    original_detection_index: int
    model_id: int
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    fingerprint_status: str
    film_surface_context_enabled: bool | None
    model_settings: CellModelSettings | None

    @property
    def class_order(self):
        """Class IDs index the canonical visible, surface and content heads."""
        from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

        return VISIBLE_CLASSES, SURFACE_CLASSES, CONTENT_CLASSES

    @property
    def detection_index(self):
        return self.grid.detection_index


@dataclass(frozen=True)
class CellRecognition:
    """One inference result linked to its original frame, grid and model load."""
    board: "BoardRecognitionResult"
    source_image: object
    source_result: RecognitionResult
    grid: GeometryResult
    model_id: int
    checkpoint_path: str | None
    checkpoint_sha256: str | None
    fingerprint_status: str
    duration_ms: float
    execution_device: str | None = None
    execution_trace: ExecutionTrace | None = None
    film_surface_context_enabled: bool | None = None

    model_settings: CellModelSettings | None = None
    evidence: CellEvidence | None = field(default=None, init=False, repr=False, compare=False)

    def publish(self, frame: "Frame") -> CellEvidence:
        if self.source_image is not frame.image:
            raise ValueError('Cell recognition belongs to another acquisition')
        if self.evidence is None:
            result = self.source_result
            geometry = result.publish_geometry(frame)
            index = next(i for i, grid in enumerate(result.grids) if grid is self.grid)
            geometry_index = index if result.geometry_indices is None else result.geometry_indices[index]
            local = self.grid.detection_index
            original = local if result.detection_indices is None else result.detection_indices[local]
            lock_arrays(*vars(self.board).values())
            evidence = CellEvidence(
                self.board, frame, geometry, self.grid, geometry_index, original, self.model_id,
                self.checkpoint_path, self.checkpoint_sha256, self.fingerprint_status,
                self.film_surface_context_enabled, self.model_settings,
            )
            object.__setattr__(self, 'evidence', evidence)
        elif self.evidence.source is not frame:
            raise ValueError('Cell recognition belongs to another acquisition')
        return self.evidence

    def summary(self):
        board = self.board
        valid = int(board.extraction_valid.sum())
        invalid = board.rows * board.columns - valid
        mode = '' if self.film_surface_context_enabled is None else (
            '; FiLM surface board context: enabled' if self.film_surface_context_enabled else '; FiLM surface board context: bypassed')
        return (f'Recognized {board.rows} × {board.columns}: {valid} valid, '
                f'{invalid} invalid; {self.duration_ms:.1f} ms; '
                f'device: {self.execution_device or "unavailable"}{mode}')


@dataclass(frozen=True)
class NumericRecognition:
    inference: object
    source_image: object
    source_result: RecognitionResult | None
    detection_index: int
    detection: Detection
    crop: Crop
    crop_image: object
    model_id: int
    checkpoint_path: str
    checkpoint_sha256: str | None
    fingerprint_status: str
    execution_device: str
    duration_ms: float
    checkpoint_epoch: int | None = None
    execution_trace: ExecutionTrace | None = None

    evidence: "NumericEvidence | None" = field(default=None, init=False, repr=False, compare=False)

    def publish(self, source: "Frame"):
        if self.source_image is not source.image:
            raise ValueError('Numeric recognition belongs to another acquisition')
        if self.evidence is not None:
            if self.evidence.source is not source:
                raise ValueError('Numeric recognition belongs to another acquisition')
            return self.evidence
        index = self.detection_index
        result = self.source_result
        if (result is None or type(index) is not int or not 0 <= index < len(result.detections)
                or result.detections[index] is not self.detection
                or self.detection.name not in ('timer', 'mine_counter')):
            raise ValueError('Numeric recognition belongs to another detection')
        detected = result.publish_detection(source)
        original = index if result.detection_indices is None else result.detection_indices[index]
        logits = getattr(self.inference, 'frame_logits', None)
        if isinstance(logits, np.ndarray):
            logits.setflags(write=False)
        evidence = NumericEvidence(
            source, detected, original, index, self.inference, self.crop, self.crop_image,
            self.model_id, self.checkpoint_path, self.checkpoint_sha256, self.fingerprint_status,
            self.execution_device, self.duration_ms, self.checkpoint_epoch,
        )
        object.__setattr__(self, 'evidence', evidence)
        # The accepted binding replaces the request envelope for Live lookup.
        object.__setattr__(self, 'source_result', None)
        return evidence


@dataclass(frozen=True, eq=False)
class NumericEvidence:
    """Original numeric inference with its extraction and detection binding.

    Pillow inputs and the inference package's CPU tensor are borrowed for
    reading. Consumers must copy them before editing.
    """
    source: "Frame"
    detection: DetectionResult
    original_detection_index: int
    detection_index: int
    inference: object
    crop: Crop
    crop_image: object
    model_id: int
    checkpoint_path: str
    checkpoint_sha256: str | None
    fingerprint_status: str
    execution_device: str
    duration_ms: float
    checkpoint_epoch: int | None
    value: int | None = field(init=False, default=None)

    def __post_init__(self):
        digits = self.text.removeprefix('-')
        if digits.isascii() and digits.isdecimal():
            try:
                value = int(self.text)
            except ValueError:
                return
            object.__setattr__(self, 'value', value)

    @property
    def display_detection(self):
        return self.detection.detections[self.original_detection_index]

    @property
    def text(self):
        return self.inference.text


@dataclass(frozen=True)
class NumericFailure:
    detection: Detection
    error: str
    details: str


@dataclass(frozen=True)
class CompleteRecognition:
    """One Run All outcome; successful cells are keyed by detection index."""
    result: RecognitionResult
    cell_status: str
    error: str | None = None
    error_details: str | None = None
    numeric_results: dict = field(default_factory=dict)
    numeric_errors: dict = field(default_factory=dict)
    numeric_status: str = 'not_attempted'
    geometry_error: str | None = None
    geometry_error_details: str | None = None
    cell_results: dict = field(default_factory=dict)
    cell_errors: dict = field(default_factory=dict)

    operation_spans: dict[tuple[str, int | None], int] = field(default_factory=dict)

    @property
    def cell(self):
        """The old Run All target, if recognition of that grid succeeded."""
        grid = self.result.cell_target()
        return None if grid is None else self.cell_results.get(grid.detection_index)


def validate_region(region, width, height):
    if width <= 0 or height <= 0:
        raise ValueError("Monitor dimensions must be positive")
    if region is None:
        return (0, 0, width, height)
    if len(region) != 4 or any(not isinstance(v, int) or isinstance(v, bool) for v in region):
        raise ValueError("Region must contain four integers")
    x, y, w, h = region
    if x < 0 or y < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise ValueError("Capture region must be nonempty and contained within the monitor")
    return x, y, w, h
