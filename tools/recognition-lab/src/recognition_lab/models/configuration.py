"""Checkpoint path handling and sequential configured-model loading."""
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from .identity import fingerprint_before_load

MODEL_KEYS = ('yolo', 'phase', 'cell', 'numeric')
DEFAULT_CHECKPOINT_FILENAMES = {
    'yolo': 'detection.pt',
    'phase': 'geometry.pt',
    'cell': 'cell_recognition.pt',
    'numeric': 'numeric_recognition.pt',
}


def model_directory(root):
    return root / 'models'


def default_checkpoint_paths(root):
    return {key: model_directory(root) / filename for key, filename in DEFAULT_CHECKPOINT_FILENAMES.items()}



@dataclass(frozen=True)
class PreparationOutcome:
    key: str
    load: str
    preparation: str
    available: bool
    changed: bool
    detail: str = ''
    error: str = ''

    # Keep the original three-field iteration used by existing integrations.
    def __iter__(self):
        return iter((self.key, self.load, self.detail))

    def __getitem__(self, index):
        return (self.key, self.load, self.detail)[index]


@dataclass(frozen=True)
class PreparationFailure:
    request: tuple
    signature: tuple | None
    error: str


class PreparationState:
    """Per-model warm-up state owned by one pipeline."""

    def __init__(self):
        self._signatures: dict[str, tuple] = {}
        self._failures: dict[str, PreparationFailure] = {}

    def signature(self, key: str) -> tuple | None:
        return self._signatures.get(key)

    def failure(self, key: str) -> PreparationFailure | None:
        return self._failures.get(key)

    def record_success(self, key: str, signature: tuple) -> None:
        self._signatures[key] = signature
        self.clear_failure(key)

    def record_failure(self, key: str, failure: PreparationFailure) -> None:
        self.clear_signature(key)
        self._failures[key] = failure

    def clear_signature(self, key: str) -> None:
        self._signatures.pop(key, None)

    def clear_failure(self, key: str) -> None:
        self._failures.pop(key, None)

    def reset(self, key: str) -> None:
        self.clear_signature(key)
        self.clear_failure(key)


def model_token(pipeline, key):
    return getattr(pipeline, key), getattr(pipeline, key + '_id')


def summary(outcomes, unconfigured=0):
    configured = len(outcomes)
    prepared = sum(o.preparation in ('prepared', 'reused') and o.available for o in outcomes)
    loading_failed = sum(o.load == 'failed' for o in outcomes)
    warm_failed = sum(o.preparation == 'failed' for o in outcomes)
    disabled = sum(o.preparation == 'disabled' and o.available for o in outcomes)
    reused = sum(o.preparation == 'reused' and o.available for o in outcomes)
    if configured and reused == configured:
        text = f'Ready — {reused} prepared model(s) reused'
    elif configured and disabled == configured:
        text = f'Ready — {disabled} model(s) loaded, warm-up disabled'
    else:
        text = f'{prepared}/{configured} model(s) prepared'
        if not loading_failed and not warm_failed: text = 'Ready — ' + text
    parts = []
    if disabled and disabled != configured: parts.append(f'{disabled} warm-up disabled')
    if loading_failed: parts.append(f'{loading_failed} load failed')
    if warm_failed: parts.append(f'{warm_failed} warm-up failed')
    if unconfigured: parts.append(f'{unconfigured} unconfigured')
    return text + (' — ' + ', '.join(parts) if parts else '')


def checkpoint_path(value, root):
    if not value.strip():
        return None
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else model_directory(root) / path).resolve()


def effective_checkpoint_path(value, key, root):
    path = checkpoint_path(value, root)
    default = default_checkpoint_paths(root)[key].resolve()
    return None if path is None or (path == default and not path.is_file()) else path


def stored_path(value, root):
    path = checkpoint_path(value, root)
    if path is None:
        return ''
    try:
        return str(path.relative_to(model_directory(root).resolve()))
    except ValueError:
        return str(path)


def reusable(pipeline, key, path, device):
    identity = getattr(pipeline, key + '_identity')
    if (getattr(pipeline, key) is None or identity is None or not identity.sha256
            or getattr(pipeline, key + '_path') != path):
        return False
    if key in ('cell', 'numeric') and getattr(pipeline, key + '_requested_device', None) != device:
        return False
    digest, _, _ = fingerprint_before_load(path)
    return digest is not None and digest == identity.sha256


def load_configured(pipeline, configurations, progress, *, settings=None, warm_up=False, force=False, raise_load=False):
    outcomes = []
    bulk_start = perf_counter()
    state = pipeline.preparation
    for key, path, device in configurations:
        if path is None:
            continue
        before_model, before_id = model_token(pipeline, key)
        started = perf_counter()
        progress(key, 'loading' if settings is None else f'Loading {dict(yolo="detection", phase="geometry", cell="cell recognition", numeric="numeric recognition")[key]} model…')
        preparation, detail, error = 'not attempted', '', ''
        try:
            if not force and reusable(pipeline, key, path, device):
                load = 'reused'
            else:
                loading_start = perf_counter()
                loader = getattr(pipeline, 'load_' + key)
                if key in ('cell', 'numeric'): loader(str(path), device)
                else: loader(str(path))
                state.reset(key)
                load = 'loaded'
                if settings is not None: detail = f'checkpoint loading {(perf_counter() - loading_start) * 1000:.3f} ms'
        except Exception as exc:
            if raise_load: raise
            load = 'failed'
            error = f'{type(exc).__name__}: {exc}'
            detail = error
        if settings is not None and load != 'failed':
            if not warm_up:
                preparation = 'disabled'
                detail += '; warm-up disabled'
            else:
                signature = None
                try:
                    from .preparation import preparation_key, preparation_request_key, warm_model, still_on_device
                    signature = preparation_key(pipeline, key, settings)
                    if state.signature(key) == signature and still_on_device(pipeline, key, settings):
                        state.clear_failure(key)
                        preparation = 'reused'
                        detail += '; reused prepared model'
                    else:
                        state.clear_signature(key)
                        execution_device, shapes, device_ms, warm_ms = warm_model(pipeline, key, settings, progress)
                        if not still_on_device(pipeline, key, settings):
                            raise RuntimeError(f'actual execution device differs from {execution_device}')
                        state.record_success(key, signature)
                        preparation = 'prepared'
                        detail += f'; warmed; device {execution_device}; inputs {shapes}; warm-up {warm_ms:.3f} ms'
                        if device_ms is not None: detail += f'; device preparation {device_ms:.3f} ms'
                except Exception as exc:
                    state.clear_signature(key)
                    preparation = 'failed'
                    error = f'{type(exc).__name__}: {exc}'
                    request = preparation_request_key(pipeline, key, settings)
                    if getattr(pipeline, key) is None:
                        try:
                            signature = preparation_key(pipeline, key, settings)
                        except Exception:
                            signature = None
                    state.record_failure(key, PreparationFailure(request, signature, error))
                    detail += f'; warm-up failed: {error}'
            detail += f'; total {(perf_counter() - started) * 1000:.3f} ms'
        after_model, after_id = model_token(pipeline, key)
        available = after_model is not None
        changed = before_model is not after_model or before_id != after_id
        if not available and preparation == 'failed': detail += '; model unavailable'
        outcome = PreparationOutcome(key, load, preparation, available, changed, detail, error)
        outcomes.append(outcome)
        progress(key, f'{load}: {detail}' if detail else load)
    if settings is not None:
        progress('total', f'preparation wall {(perf_counter() - bulk_start) * 1000:.3f} ms')
    return outcomes
