"""Checkpoint path handling and sequential configured-model loading."""
from pathlib import Path

from .model_identity import fingerprint_before_load

MODEL_KEYS = ('yolo', 'phase', 'cell', 'numeric')


def checkpoint_path(value, root):
    if not value.strip():
        return None
    path = Path(value.strip()).expanduser()
    return (path if path.is_absolute() else root / path).resolve()


def stored_path(value, root):
    path = checkpoint_path(value, root)
    if path is None:
        return ''
    try:
        return str(path.relative_to(root.resolve()))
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


def load_configured(pipeline, configurations, progress):
    outcomes = []
    for key, path, device in configurations:
        if path is None:
            continue
        progress(key, 'loading')
        try:
            if reusable(pipeline, key, path, device):
                outcome, detail = 'reused', ''
            else:
                loader = getattr(pipeline, 'load_' + key)
                if key in ('cell', 'numeric'):
                    loader(str(path), device)
                else:
                    loader(str(path))
                outcome, detail = 'loaded', ''
        except Exception as exc:
            outcome, detail = 'failed', f'{type(exc).__name__}: {exc}'
        outcomes.append((key, outcome, detail))
        progress(key, f'{outcome}: {detail}' if detail else outcome)
    return outcomes
