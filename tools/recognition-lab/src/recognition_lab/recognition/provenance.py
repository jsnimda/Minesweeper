"""Immutable stage provenance, validation and pending-settings comparison."""
from dataclasses import dataclass, field
import math
from grid_geometry.recognition.inference_policy import FULL_TILES, INFERENCE_POLICIES, supported_inference_policy
from ..models.configuration import checkpoint_path

from ..paths import PROJECT_ROOT


@dataclass(frozen=True)
class DetectionProvenance:
    requested_device: str
    resolved_device: str
    checkpoint_path: str | None
    model_id: int | None
    requested_image_size: int
    confidence: float
    effective_image_size: tuple[int, int] | None = None
    checkpoint_sha256: str | None = None
    fingerprint_status: str = 'unavailable'
    restored: bool = field(default=False, init=False, compare=False, repr=False)


@dataclass(frozen=True)
class GeometryProvenance:
    requested_device: str
    resolved_device: str
    checkpoint_path: str | None
    model_id: int | None
    padding: int
    batch_size: int = 8
    checkpoint_sha256: str | None = None
    fingerprint_status: str = 'unavailable'
    inference_policy: str = FULL_TILES
    restored: bool = field(default=False, init=False, compare=False, repr=False)


def matches_loaded_model(provenance, model_id, identity):
    if provenance is None or model_id is None:
        return False
    if getattr(provenance, 'restored', False):
        return bool(provenance.checkpoint_sha256
                    and provenance.checkpoint_sha256 == getattr(identity, 'sha256', None))
    return provenance.model_id == model_id


def validation_errors(settings, stage, available_devices=None):
    """Only validate fields used by the requested stage(s)."""
    if stage not in ('detection', 'geometry', 'all'):
        raise ValueError('Unknown inference stage')
    errors = []
    if settings.device not in ('auto', 'cpu', 'cuda', 'mps'):
        errors.append('Choose a supported device')
    elif available_devices is not None and settings.device != 'auto' and settings.device not in available_devices:
        errors.append(f'{settings.device} device is unavailable')
    if stage in ('detection', 'all'):
        if type(settings.imgsz) is not int or not 32 <= settings.imgsz <= 8192:
            errors.append('YOLO image size must be an integer from 32 to 8192')
        if not isinstance(settings.confidence, (int, float)) or isinstance(settings.confidence, bool) or not math.isfinite(settings.confidence) or not 0 <= settings.confidence <= 1:
            errors.append('Confidence must be between 0 and 1')
    if stage in ('geometry', 'all'):
        if type(settings.padding) is not int or not 0 <= settings.padding <= 2000:
            errors.append('Initial search padding must be an integer from 0 to 2000 pixels')
        if type(settings.batch_size) is not int or not 1 <= settings.batch_size <= 128:
            errors.append('Inference batch size must be an integer from 1 to 128')
        if not supported_inference_policy(settings.inference_policy):
            errors.append('Choose a supported geometry inference method')
    return tuple(errors)


def require_settings(settings, stage):
    errors = validation_errors(settings, stage)
    if errors:
        raise ValueError('; '.join(errors))


def _path(path):
    if not path:
        return None
    try:
        resolved = checkpoint_path(str(path), PROJECT_ROOT)
        return str(resolved) if resolved is not None else None
    except (OSError, ValueError, RuntimeError):
        return str(path)



def stage_mismatches(settings, provenance, loaded_path, model_id, editable_path):
    """Compare requests and model identity, never compare auto with its resolution."""
    if provenance is None:
        return None
    differences = []
    for label, current, old in [('requested device', settings.device, provenance.requested_device),
                                ('loaded model identity', model_id, provenance.model_id),
                                ('loaded checkpoint', _path(loaded_path), _path(provenance.checkpoint_path)),
                                ('editable checkpoint path', _path(editable_path), _path(loaded_path))]:
        if current != old:
            differences.append(label)
    if getattr(provenance, 'restored', False):
        differences.append('recorded model load from another session')
    elif provenance.model_id is None:
        differences.append('recorded model identity unavailable')
    if provenance.checkpoint_path is None:
        differences.append('recorded checkpoint unavailable')
    if isinstance(provenance, DetectionProvenance):
        pairs = [('YOLO image size', settings.imgsz, provenance.requested_image_size),
                 ('confidence', settings.confidence, provenance.confidence)]
    else:
        pairs = [('initial search padding', settings.padding, provenance.padding),
                 ('inference batch size', settings.batch_size, provenance.batch_size),
                 ('geometry inference method', settings.inference_policy, provenance.inference_policy)]
    differences.extend(label for label, current, old in pairs if current != old)
    return tuple(differences)


def stage_summary(label, settings, provenance, loaded_path, model_id, editable_path):
    if provenance is None:
        return f'{label}: no recorded completed configuration'
    mismatch = stage_mismatches(settings, provenance, loaded_path, model_id, editable_path)
    state = 'Matches pending settings' if not mismatch else 'Differs: ' + ', '.join(mismatch)
    common = (f'requested device {provenance.requested_device}; resolved device {provenance.resolved_device}; '
              f'checkpoint {provenance.checkpoint_path or "unavailable"}; load ID {provenance.model_id}; '
              f'SHA-256 {provenance.checkpoint_sha256 or provenance.fingerprint_status}')
    if isinstance(provenance, DetectionProvenance):
        detail = f'requested size {provenance.requested_image_size}; confidence {provenance.confidence}'
    else:
        detail = (f'compact boundary-first · {INFERENCE_POLICIES[provenance.inference_policy]}; '
                  f'initial search padding {provenance.padding}; '
                  f'inference batch size {provenance.batch_size}')
    return f'{label}: {state}\n{common}\n{detail}'
