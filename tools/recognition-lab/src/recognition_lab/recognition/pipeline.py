"""Reusable, capture-independent inference pipeline."""
from dataclasses import dataclass, replace
from pathlib import Path
from functools import lru_cache
from itertools import count
from time import perf_counter, perf_counter_ns
import traceback
import math
import numpy as np
from PIL import Image
from grid_geometry.recognition.inference_policy import FULL_TILES
from .results import (CellModelSettings, CellRecognition, CompleteRecognition, Crop, Detection, GeometryResult, RecognitionResult,
                      NumericRecognition, NumericAttemptPerformance, RunPerformance, StagePerformance)
from .trace import trace_scope, traced_job
from .provenance import DetectionProvenance, GeometryProvenance, matches_loaded_model, require_settings
from ..devices import device_for
from ..models.configuration import PreparationState
from ..models.identity import fingerprint_before_load, identity_after_load

_MODEL_IDS = count(1)


def _is_tensor_like(value):
    return all(hasattr(value, attribute) for attribute in ('shape', 'dtype', 'numel', 'element_size', 'device'))


def _detection_raw_entries(raw, prefix='raw'):
    """Parse the supported Ultralytics raw detection dictionary contract."""
    if not isinstance(raw, dict) or not raw:
        return None
    keys = set(raw)
    if keys == {'boxes', 'scores', 'feats'}:
        entries = []
        for key in ('boxes', 'scores'):
            value = raw[key]
            if not _is_tensor_like(value):
                return None
            entries.append((f'{prefix}.{key}', value, None))
        feats = raw['feats']
        if _is_tensor_like(feats):
            entries.append((f'{prefix}.feats', feats, None))
        elif isinstance(feats, (list, tuple)) and feats and all(_is_tensor_like(item) for item in feats):
            entries.extend((f'{prefix}.feats.{index}', item, None) for index, item in enumerate(feats))
        else:
            return None
        return tuple(entries)
    if keys <= {'one2many', 'one2one'}:
        entries = []
        for key, value in raw.items():
            parsed = _detection_raw_entries(value, f'{prefix}.{key}')
            if parsed is None:
                return None
            entries.extend(parsed)
        return tuple(entries)
    return None


def _detection_output_entries(output):
    if _is_tensor_like(output):
        return (('predictions', output, None),)
    if isinstance(output, (tuple, list)) and output:
        if all(_is_tensor_like(item) for item in output):
            if len(output) == 1:
                return (('predictions', output[0], None),)
            return tuple((f'predictions_{index}', item, None) for index, item in enumerate(output))
        if len(output) == 2 and _is_tensor_like(output[0]) and isinstance(output[1], dict):
            raw_entries = _detection_raw_entries(output[1])
            if raw_entries is None:
                return None
            return (('predictions', output[0], None), *raw_entries)
    return None


@lru_cache(maxsize=1)
def _detection_predictor():
    from ultralytics.models.yolo.detect import DetectionPredictor

    class InstrumentedDetectionPredictor(DetectionPredictor):
        def inference(self, im, *args, **kwargs):
            if not trace_scope.is_active():
                return super().inference(im, *args, **kwargs)
            input_tensors = trace_scope.describe_tensors((('images', im, 'NCHW'),))
            captured = {}

            def output_tensors():
                if 'predictions' not in captured:
                    return None
                entries = _detection_output_entries(captured['predictions'])
                return None if entries is None else trace_scope.describe_tensors(entries)

            with trace_scope('Detection model forward (host call)', inputs=int(im.shape[0]), passes=1,
                             device=str(self.device), forward_subsystem='detection', forward_operation='predict',
                             input_tensors=input_tensors, output_tensors=output_tensors):
                predictions = super().inference(im, *args, **kwargs)
                captured['predictions'] = predictions
                return predictions

    return InstrumentedDetectionPredictor


class CellGridError(ValueError):
    """A grid-specific input failure that does not invalidate the model."""


def _validate_cell_grid(grid):
    for values in grid.accepted_geometry:
        try:
            edges = np.asarray(values)
            valid = (edges.ndim == 1 and edges.size >= 2 and edges.dtype.kind in 'iuf'
                     and np.isfinite(edges).all() and (np.diff(edges.astype(np.float64)) > 0).all())
        except (TypeError, ValueError, OverflowError) as exc:
            raise CellGridError('Invalid grid edge coordinates') from exc
        if not valid:
            raise CellGridError('Invalid grid edge coordinates')


def _rgb_image(image):
    """Reuse RGB images; convert other modes with Pillow's normal semantics."""
    if isinstance(image, np.ndarray):
        return Image.fromarray(image)
    return image if image.mode == 'RGB' else image.convert('RGB')


def _native_rgb_array(image):
    """Materialize the native RGB pixels without a redundant Pillow image copy."""
    return image if isinstance(image, np.ndarray) else np.asarray(_rgb_image(image))


def _attach_upstream(result, trace):
    result.execution_trace = trace
    return result


def _attach_detection(result, trace):
    result.detection_trace = trace
    return _attach_upstream(result, trace)


def _attach_complete(outcome, trace):
    outcome.result.execution_trace = trace
    return outcome


def _attach_value(value, trace):
    return replace(value, execution_trace=trace)



@dataclass(frozen=True)
class Settings:
    device: str = 'auto'
    imgsz: int = 1280
    confidence: float = .25
    padding: int = 0
    batch_size: int = 8
    inference_policy: str = FULL_TILES


class Pipeline:
    def __init__(self):
        self.film_surface_context_enabled = True
        self.yolo = None
        self.yolo_path = None
        self.yolo_id = None
        self.yolo_identity = None
        self.phase = None
        self.phase_path = None
        self.phase_id = None
        self.phase_identity = None
        self.cell = None
        self.cell_path = None
        self.cell_id = None
        self.cell_identity = None
        self.numeric = self.numeric_path = self.numeric_id = self.numeric_identity = None
        self.cell_requested_device = self.numeric_requested_device = None
        self.preparation = PreparationState()

    def load_numeric(self, path, device='auto'):
        from numeric_recognition.checkpoints import load_model_from_checkpoint
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Numeric recognition model not found: {path}')
        fingerprint, signature, status = fingerprint_before_load(path)
        loaded = load_model_from_checkpoint(path, device=device_for(device))
        identity = identity_after_load(path, fingerprint, signature, status, loaded.model)
        self.preparation.reset('numeric')
        self.numeric, self.numeric_path, self.numeric_id, self.numeric_identity = loaded, path, next(_MODEL_IDS), identity
        self.numeric_requested_device = device

    def unload_numeric(self):
        self.preparation.reset('numeric')
        self.numeric = self.numeric_path = self.numeric_id = self.numeric_identity = None
        self.numeric_requested_device = None

    @traced_job('Numeric recognition API', _attach_value)
    def recognize_numeric(self, image, result, index):
        from numeric_recognition.inference import recognize_numeric
        if (image is None or result is None or self.yolo is None
                or not matches_loaded_model(result.detection_provenance, self.yolo_id, self.yolo_identity)):
            raise ValueError('A screenshot and current detection result are required')
        if self.numeric is None:
            raise RuntimeError('Load a numeric recognition model first')
        if type(index) is not int or not 0 <= index < len(result.detections):
            raise ValueError('Select a numeric detection')
        detection = result.detections[index]
        if detection.name not in ('mine_counter', 'timer'):
            raise ValueError('Selected detection is not numeric')
        box = detection.box
        if len(box) != 4 or not all(math.isfinite(v) for v in box) or box[0] >= box[2] or box[1] >= box[3]:
            raise ValueError('Invalid detection box')
        raw = (math.floor(box[0]), math.floor(box[1]), math.ceil(box[2]), math.ceil(box[3]))
        width, height = (image.shape[1], image.shape[0]) if isinstance(image, np.ndarray) else image.size
        bounds = (max(0, raw[0]), max(0, raw[1]), min(width, raw[2]), min(height, raw[3]))
        if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
            raise ValueError('Empty detection crop')
        with trace_scope("Numeric crop extraction"):
            crop = (Image.fromarray(image[bounds[1]:bounds[3], bounds[0]:bounds[2]])
                    if isinstance(image, np.ndarray) else _rgb_image(image.crop(bounds)))
        started = perf_counter()
        with trace_scope("Numeric inference API"):
            inference = recognize_numeric(self.numeric, crop, trace=trace_scope)
        duration = (perf_counter() - started) * 1000
        identity = self.numeric_identity
        return NumericRecognition(inference, image, result, index, detection, Crop(bounds, raw != bounds), crop,
                                  self.numeric_id, str(self.numeric_path), identity.sha256,
                                  identity.fingerprint_status, str(next(self.numeric.model.parameters()).device), duration,
                                  self.numeric.metadata.get('epoch'))

    def load_cell(self, path, device='auto'):
        from cell_recognition.checkpoints import load_model_from_checkpoint
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'Cell recognition model not found: {path}')
        resolved = device_for(device)
        fingerprint, signature, status = fingerprint_before_load(path)
        loaded = load_model_from_checkpoint(path, device=resolved)
        identity = identity_after_load(path, fingerprint, signature, status, loaded.model)
        self.preparation.reset('cell')
        self.cell, self.cell_path, self.cell_id, self.cell_identity = loaded, path, next(_MODEL_IDS), identity
        self.cell_requested_device = device

    def unload_cell(self):
        self.preparation.reset('cell')
        self.cell = self.cell_path = self.cell_id = self.cell_identity = None
        self.cell_requested_device = None

    def geometry_is_current(self, result):
        if result is None or self.yolo is None or self.phase is None:
            return False
        detection, geometry = result.detection_provenance, result.geometry_provenance
        return (matches_loaded_model(detection, self.yolo_id, self.yolo_identity)
                and matches_loaded_model(geometry, self.phase_id, self.phase_identity))

    def model_ids(self):
        return self.yolo_id, self.phase_id, self.cell_id

    @traced_job('Run All', _attach_complete)
    def run_all(self, image, settings, model_ids, numeric_id=None, *, progress=None, check_cancel=None):
        """Measure sequential worker computation, excluding capture, loading and UI work.

        Successful accelerator stages materialize outputs on the host (cell inference
        also synchronizes its stages). These are elapsed wall times, not kernel times.
        Failed accelerator calls may leave work queued and are labeled accordingly.
        """
        def require_models():
            if self.model_ids() != model_ids or self.numeric_id != numeric_id:
                raise RuntimeError('Loaded models changed during recognition')
        require_models()
        started = perf_counter()
        run_start = perf_counter_ns()
        stage_start = perf_counter_ns()
        operation_spans = {}
        with trace_scope("Detection stage") as span:
            detected = self.detect(image, settings)
        operation_spans["yolo", None] = span
        detection_ms = (perf_counter_ns() - stage_start) / 1e6
        require_models()
        result = detected
        geometry_error = geometry_details = None
        geometry_ms = None
        geometry_status = 'skipped (no model)'
        if model_ids[1] is not None:
            stage_start = perf_counter_ns()
            geometry_status = 'completed'
            try:
                with trace_scope("Geometry stage") as span:
                    result = self.geometry(image, detected, settings)
                operation_spans["geometry", None] = span
            except Exception as exc:
                if numeric_id is None:
                    raise
                geometry_status = 'failed'
                geometry_error = f'{type(exc).__name__}: {exc}'
                geometry_details = traceback.format_exc()[-12000:]
            geometry_ms = (perf_counter_ns() - stage_start) / 1e6
        require_models()
        numeric_results, numeric_errors, attempts = {}, {}, []
        eligible = sum(d.name in ('mine_counter', 'timer') for d in result.detections)
        numeric_ms = None
        if numeric_id is not None:
            stage_start = perf_counter_ns()
            with trace_scope("Numeric recognition stage"):
                for index, detection in enumerate(result.detections):
                    if detection.name not in ('mine_counter', 'timer'):
                        continue
                    attempt_start = perf_counter_ns()
                    try:
                        with trace_scope(f"{detection.name} (detection {index + 1})") as span:
                            numeric_results[index] = self.recognize_numeric(image, result, index)
                    except Exception as exc:
                        error_text = f'{type(exc).__name__}: {exc}'
                        numeric_errors[index] = (error_text, traceback.format_exc()[-12000:])
                        attempts.append(NumericAttemptPerformance(index, detection.name, 'failed',
                                                                   (perf_counter_ns() - attempt_start) / 1e6,
                                                                   error=error_text))
                    else:
                        operation_spans["numeric", index] = span
                        value = numeric_results[index]
                        attempts.append(NumericAttemptPerformance(
                            index, detection.name, 'completed', (perf_counter_ns() - attempt_start) / 1e6,
                            getattr(value, 'duration_ms', None), getattr(getattr(value, 'crop_image', None), 'size', None),
                            getattr(value.inference, 'input_size', None), getattr(value, 'execution_device', None)))
                    require_models()
            numeric_ms = (perf_counter_ns() - stage_start) / 1e6
        numeric_status = 'completed' if numeric_id is not None else 'no_model'
        cell, error, details = None, None, None
        cell_results, cell_errors, cell_attempts = {}, {}, []
        cell_ms = None
        if model_ids[2] is None:
            status = 'no_model'
        else:
            targets = sorted((grid for grid in result.grids
                              if 0 <= grid.detection_index < len(result.detections)
                              and result.detections[grid.detection_index].name == 'grid'
                              and grid.accepted_geometry is not None),
                             key=lambda grid: grid.detection_index)
            if not targets:
                status = 'no_geometry'
            else:
                stage_start = perf_counter_ns()
                with trace_scope("Cell recognition stage"):
                    for ordinal, grid in enumerate(targets, 1):
                        if check_cancel is not None:
                            check_cancel()
                        require_models()
                        if progress is not None:
                            progress('cell recognition', f'Grid {grid.detection_index + 1} ({ordinal}/{len(targets)})')
                        attempt_start = perf_counter_ns()
                        try:
                            with trace_scope(f"Grid (detection {grid.detection_index + 1})") as span:
                                _validate_cell_grid(grid)
                                value = self.recognize_cells(image, result, grid)
                        except CellGridError as exc:
                            require_models()
                            error_text = f'{type(exc).__name__}: {exc}'
                            cell_errors[grid.detection_index] = (error_text, traceback.format_exc()[-12000:])
                            cell_attempts.append((grid.detection_index, 'failed', (perf_counter_ns() - attempt_start) / 1e6))
                        else:
                            operation_spans["cell", grid.detection_index] = span
                            cell_results[grid.detection_index] = value
                            cell_attempts.append((grid.detection_index, 'completed', (perf_counter_ns() - attempt_start) / 1e6))
                cell_ms = (perf_counter_ns() - stage_start) / 1e6
                cell = cell_results.get(targets[0].detection_index)
                status = 'failed' if cell_errors else 'completed'
                if cell_errors:
                    error, details = next(iter(cell_errors.values()))
        require_models()
        total_ms = (perf_counter_ns() - run_start) / 1e6
        keys = ('yolo', 'phase', 'cell', 'numeric')
        identities = tuple(getattr(self, key + '_identity') for key in keys)
        paths = tuple(str(path) if path is not None else None for path in
                      (getattr(self, key + '_path') for key in keys))
        board = cell.board if cell is not None and len(cell_attempts) == 1 else None
        valid = getattr(board, 'extraction_valid', None)
        cell_shape = getattr(getattr(board, 'cell_images', None), 'shape', ())
        cell_input_size = (int(cell_shape[-2]), int(cell_shape[-3])) if len(cell_shape) >= 3 else None
        result.run_performance = RunPerformance(
            total_ms, StagePerformance('completed', detection_ms),
            StagePerformance(geometry_status, geometry_ms),
            StagePerformance('failed' if numeric_errors else ('completed' if numeric_id is not None else 'skipped (no model)'), numeric_ms),
            StagePerformance(status if status in ('completed', 'failed') else f'skipped ({status})', cell_ms),
            eligible, tuple(attempts), ((image.shape[1], image.shape[0]) if isinstance(image, np.ndarray) else getattr(image, 'size', None)), (*model_ids, numeric_id), paths,
            tuple(getattr(identity, 'sha256', None) for identity in identities),
            int(valid.size) if valid is not None else None, int(valid.sum()) if valid is not None else None,
            getattr(cell, 'execution_device', None) if len(cell_attempts) == 1 else None, cell_input_size, tuple(cell_attempts))
        result.timings['job wall ms'] = (perf_counter() - started) * 1000
        result.job_scope = 'all'
        result.job_cell_status = status
        return CompleteRecognition(result, status, error=error, error_details=details,
                                   numeric_results=numeric_results, numeric_errors=numeric_errors,
                                   numeric_status=numeric_status, geometry_error=geometry_error,
                                   geometry_error_details=geometry_details, cell_results=cell_results,
                                   cell_errors=cell_errors, operation_spans=operation_spans)

    @traced_job('Cell recognition API', _attach_value)
    def recognize_cells(self, image, result, grid):
        """Recognize the selected accepted grid in native screenshot coordinates."""
        if image is None:
            raise ValueError('Open or capture an image first')
        if self.cell is None:
            raise RuntimeError('Load a cell recognition model first')
        if result is None or grid is None or not any(candidate is grid for candidate in result.grids):
            raise ValueError('Select a grid with current geometry')
        if not self.geometry_is_current(result):
            raise ValueError('Detection or geometry model has changed; rerun the affected stage')
        if (not 0 <= grid.detection_index < len(result.detections)
                or result.detections[grid.detection_index].name != 'grid'):
            raise ValueError('Selected geometry does not belong to a grid detection')
        edges = grid.accepted_geometry
        if edges is None:
            raise ValueError('Selected grid has no accepted geometry')
        from cell_recognition.checkpoints import REFERENCE_EXTRACTOR
        from cell_recognition.inference import recognize_board
        from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE

        film = self.cell.spec.architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
        bypass = film and not self.film_surface_context_enabled
        start = perf_counter()
        rgb = _native_rgb_array(image)
        execution_device = str(next(self.cell.model.parameters()).device)
        options = {'bypass_surface_context': True} if bypass else {}
        board = recognize_board(self.cell, rgb, *edges, trace=trace_scope, **options)
        duration = (perf_counter() - start) * 1000
        identity = self.cell_identity
        metadata = getattr(self.cell, 'metadata', {})
        model_settings = CellModelSettings(
            self.cell.spec.architecture, metadata.get('extraction_implementation', REFERENCE_EXTRACTOR),
            tuple(metadata.get('preprocessing', {}).items()), metadata.get('epoch'),
        )
        return CellRecognition(board, image, result, grid, self.cell_id,
                               str(self.cell_path) if self.cell_path is not None else None,
                               identity.sha256 if identity else None,
                               identity.fingerprint_status if identity else 'unavailable', duration, execution_device,
                               film_surface_context_enabled=not bypass if film else None, model_settings=model_settings)

    def load_phase(self, path):
        import torch
        from grid_geometry.models.factory import load_checkpoint_model
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'PhaseGridUNet model not found: {path}')
        fingerprint, signature, status = fingerprint_before_load(path)
        state = torch.load(path, map_location='cpu', weights_only=False)
        model = load_checkpoint_model(state).eval()
        identity = identity_after_load(path, fingerprint, signature, status, model)
        self.preparation.reset('phase')
        self.phase, self.phase_path, self.phase_id, self.phase_identity = model, path, next(_MODEL_IDS), identity

    def unload_phase(self):
        self.preparation.reset('phase')
        self.phase = self.phase_path = self.phase_id = self.phase_identity = None

    def load_yolo(self, path):
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'YOLO model not found: {path}')
        from ultralytics import YOLO
        fingerprint, signature, status = fingerprint_before_load(path)
        model = YOLO(str(path))
        names = model.names
        expected = ['game_region', 'grid', 'mine_counter', 'reset_button', 'timer', 'game_content']
        if [names[i] for i in range(len(names))] != expected:
            raise ValueError(f'Unexpected YOLO class order: {names}')
        identity = identity_after_load(path, fingerprint, signature, status, getattr(model, 'model', model))
        self.preparation.reset('yolo')
        self.yolo, self.yolo_path, self.yolo_id, self.yolo_identity = model, path, next(_MODEL_IDS), identity

    def unload_yolo(self):
        self.preparation.reset('yolo')
        self.yolo = self.yolo_path = self.yolo_id = self.yolo_identity = None

    @traced_job('Detection API', _attach_detection)
    def detect(self, image, settings):
        if self.yolo is None:
            raise RuntimeError('Load a YOLO model first')
        require_settings(settings, 'detection')
        device = device_for(settings.device)
        provenance = DetectionProvenance(settings.device, device, str(self.yolo_path) if self.yolo_path is not None else None,
                                         self.yolo_id, settings.imgsz, settings.confidence,
                                         checkpoint_sha256=self.yolo_identity.sha256 if self.yolo_identity else None,
                                         fingerprint_status=self.yolo_identity.fingerprint_status if self.yolo_identity else 'unavailable')
        start = perf_counter()
        with trace_scope("RGB to Pillow for detection"):
            source = _rgb_image(image)
        with trace_scope("YOLO predict (opaque API)", inputs=1, device=device):
            result = self.yolo.predict(source=source, imgsz=settings.imgsz, conf=settings.confidence,
                                       device=device, verbose=False, predictor=_detection_predictor())[0]
        with trace_scope("Detection output materialization", device=device):
            detections = [Detection(result.names[int(c)], float(p), tuple(map(float, b)), int(c))
                          for b, p, c in zip(result.boxes.xyxy.cpu().numpy(), result.boxes.conf.cpu().numpy(), result.boxes.cls.cpu().numpy())]
        return RecognitionResult(detections, timings={'YOLO wall ms': (perf_counter()-start)*1000,
                                                       **{f'YOLO reported {k} ms': v for k, v in result.speed.items()}},
                                 detection_provenance=provenance)

    def _geometry_output(self, result, settings, device):
        """Record the requested initial sampling policy and actual batch limit."""
        provenance = GeometryProvenance(
            requested_device=settings.device,
            resolved_device=device,
            checkpoint_path=str(self.phase_path) if self.phase_path is not None else None,
            model_id=self.phase_id,
            padding=settings.padding,
            batch_size=settings.batch_size,
            inference_policy=settings.inference_policy,
            checkpoint_sha256=self.phase_identity.sha256 if self.phase_identity else None,
            fingerprint_status=self.phase_identity.fingerprint_status if self.phase_identity else "unavailable",
        )
        detections = list(result.detections) if result.detection_result is None else ()
        output = RecognitionResult(detections, timings=result.detection_timings(),
                                   detection_provenance=result.detection_provenance,
                                   geometry_provenance=provenance, detection_trace=result.detection_trace)
        return output.reuse_detection(result.detection_result, result.detection_indices)

    @traced_job('Geometry API', _attach_upstream)
    def geometry(self, image, result, settings):
        """Use the same compact boundary-first recognizer as global evaluation."""
        from grid_geometry.recognition.boundary_recognition import recognize_boundary_adaptive
        from grid_geometry.recognition.predictor import ModelPredictor

        if self.phase is None:
            raise RuntimeError("Load a PhaseGridUNet model first")
        require_settings(settings, "geometry")
        device = device_for(settings.device)
        model = self.phase.to(device).eval()
        output = self._geometry_output(result, settings, device)
        started = perf_counter()
        with trace_scope("RGB to Pillow for geometry"):
            source = _rgb_image(image)
        for index, detection in enumerate(result.detections):
            if detection.name != "grid":
                continue
            begin = perf_counter()
            with trace_scope(f"Grid {len(output.grids) + 1} (detection {index + 1})"):
                predictor = ModelPredictor(model, device, batch_size=settings.batch_size, trace=trace_scope)
                adaptive = recognize_boundary_adaptive(
                    source, detection.box, settings.padding, predictor, inference_policy=settings.inference_policy, trace=trace_scope,
                )
            box = adaptive.plan.prepared.requested_box if adaptive.plan is not None else adaptive.search.domain
            crop = Crop(box, box[0] < 0 or box[1] < 0 or box[2] > source.width or box[3] > source.height)
            candidate = adaptive.candidate_geometry
            search = adaptive.boundary_search
            consensus = None if adaptive.validation is None else adaptive.validation.consensus
            diagnostics = {
                "recognition policy": "compact boundary-first",
                "inference policy": adaptive.inference_policy,
                "status": adaptive.status,
                "reasons": adaptive.reasons,
                "search termination": adaptive.search.termination,
                "attempted scales": tuple(trial.scale for trial in adaptive.search.trials),
                "selected scale": adaptive.selected_scale,
                "initial plan (screenshot px)": box,
                "lattice (screenshot px)": adaptive.final_lattice,
                "physical box (screenshot px)": adaptive.physical_box,
                "candidate dimensions (rows, columns)": None if candidate is None else (candidate.rows, candidate.columns),
                "preliminary inputs": len(adaptive.search.trials),
                "initial tiles": 0 if adaptive.plan is None else len(adaptive.plan.prepared.tiles),
                "final observations": 0 if search is None else len(search.observations),
                "retry observations": 0 if search is None else len(search.observations) - len(set(search.initial_indices)),
                "reused predictions": adaptive.reused_predictions,
                "inference inputs": predictor.calls,
                "forward passes": predictor.forward_passes,
                "prediction payload bytes": predictor.prediction_payload_bytes,
                "boundary disagreement": None if consensus is None else consensus.total_disagreement,
            }
            if consensus is not None:
                for side, vote in consensus.sides.items():
                    diagnostics[f"{side} boundary"] = (
                        f"{vote.status}; index {vote.lattice_index}; position {vote.physical_position}; "
                        f"votes {vote.vote_count}; disagreement {vote.disagreement}"
                    )
            times = {
                "preliminary search ms": adaptive.search_ms,
                "initial preparation ms": adaptive.final_preparation_ms,
                "final inference and search ms": adaptive.final_observation_ms,
                "global decoding ms": adaptive.global_ms,
                "inference interval ms (inclusive)": predictor.inference_ms,
                "total grid geometry ms": (perf_counter() - begin) * 1000,
            }
            output.grids.append(GeometryResult(
                detection_index=index,
                crop=crop,
                timings=times,
                diagnostics=diagnostics,
                compact_result=adaptive,
            ))
        output.timings["geometry wall ms"] = (perf_counter() - started) * 1000
        return output
