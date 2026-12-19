"""Recognition data and coordinate transforms, independent of the GUI."""
from dataclasses import dataclass, field
from .trace import ExecutionTrace
from .provenance import DetectionProvenance, GeometryProvenance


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


@dataclass
class Detection:
    name: str
    confidence: float
    box: tuple[float, float, float, float]


@dataclass
class GeometryResult:
    detection_index: int
    crop: Crop
    compact_result: object | None
    timings: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)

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


@dataclass
class RecognitionResult:
    detections: list[Detection] = field(default_factory=list)
    grids: list[GeometryResult] = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    detection_provenance: DetectionProvenance | None = None
    geometry_provenance: GeometryProvenance | None = None
    job_scope: str | None = None
    job_cell_status: str | None = None
    run_performance: object | None = None
    execution_trace: ExecutionTrace | None = None
    detection_trace: ExecutionTrace | None = None
    carried_geometry: bool = False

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
class CellRecognition:
    """One inference result linked to its original frame, grid and model load."""
    board: object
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
    incremental_session: object | None = field(default=None, repr=False, compare=False)
    carried_forward: bool = False
    film_surface_context_enabled: bool | None = None

    def summary(self):
        board = self.board
        if self.carried_forward:
            return f'Carried forward {board.rows} × {board.columns} cell predictions from the previous frame'
        valid = int(board.extraction_valid.sum())
        invalid = board.rows * board.columns - valid
        work = getattr(board, 'incremental_workload', None)
        suffix = (f'; checked {work.compared_slots}, encoded {work.encoded_slots}/{work.total_slots}, reused {work.reused_slots}'
                  if work is not None and work.targeted else '')
        mode = '' if self.film_surface_context_enabled is None else (
            '; FiLM surface board context: enabled' if self.film_surface_context_enabled else '; FiLM surface board context: bypassed')
        return (f'Recognized {board.rows} × {board.columns}: {valid} valid, '
                f'{invalid} invalid; {self.duration_ms:.1f} ms; '
                f'device: {self.execution_device or "unavailable"}{suffix}{mode}')


@dataclass(frozen=True)
class NumericRecognition:
    inference: object
    source_image: object
    source_result: RecognitionResult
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
