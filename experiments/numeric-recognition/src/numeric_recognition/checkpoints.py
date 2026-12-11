"""Versioned numeric recognition checkpoints and portable inference loading."""

from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import torch

from .config import TrainingConfig, migrate_training_settings
from .labels import CHARACTERS, CTC_BLANK_INDEX
from .models import NUMERIC_CTC_ARCHITECTURE, NumericCTCNet
from .training import select_device

CHECKPOINT_VERSION = 1


def label_contract():
    return {'characters': list(CHARACTERS), 'blank_index': CTC_BLANK_INDEX}


def preprocessing_contract():
    return {'color': 'RGB', 'normalization': 'uint8_div_255', 'min_height': 8, 'max_height': 48,
            'width': 'round_aspect_ratio', 'upscale': 'nearest', 'downscale': 'box',
            'padding': 'masked_right_zero'}


def _atomic_write(path, write):
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            write(stream)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_checkpoint(path, checkpoint):
    _atomic_write(path, lambda stream: torch.save(checkpoint, stream))


def write_json(path, data):
    payload = (json.dumps(data, indent=2, allow_nan=False) + '\n').encode('utf-8')
    _atomic_write(path, lambda stream: stream.write(payload))


def read_checkpoint(path) -> dict:
    """Load tensor/primitive checkpoint on CPU; paths are historical provenance."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(checkpoint, dict) or type(checkpoint.get('checkpoint_version')) is not int or checkpoint['checkpoint_version'] != CHECKPOINT_VERSION:
        raise ValueError('Unsupported numeric checkpoint version')
    if checkpoint.get('architecture') != NUMERIC_CTC_ARCHITECTURE:
        raise ValueError('Unsupported numeric architecture')
    if checkpoint.get('labels') != label_contract() or checkpoint.get('preprocessing') != preprocessing_contract():
        raise ValueError('Numeric checkpoint contract mismatch')
    saved = checkpoint.get('config')
    config = TrainingConfig.from_dict(saved)
    saved = migrate_training_settings(saved)
    # Do not compare re-resolved paths from another operating system.
    if saved.keys() != config.to_dict().keys() or any(saved[k] != v for k, v in config.to_dict().items()
                                                     if k not in ('dataset_root', 'run_dir')):
        raise ValueError('Checkpoint requires complete training settings')
    epoch = checkpoint.get('epoch')
    history = checkpoint.get('history')
    best_epoch = checkpoint.get('best_epoch')
    if (checkpoint.get('kind') not in ('best', 'last') or type(epoch) is not int or not 1 <= epoch <= config.epochs
            or not isinstance(history, list) or len(history) != epoch
            or any(row.get('epoch') != i for i, row in enumerate(history, 1))
            or type(best_epoch) is not int or not 1 <= best_epoch <= epoch
            or not isinstance(checkpoint.get('model_state'), dict)
            or checkpoint.get('selection_metric') != config.selection_metric):
        raise ValueError('Invalid completed epoch checkpoint')
    scores = [row['validation']['sequence_accuracy'] for row in history]
    if (best_epoch != max(range(1, epoch + 1), key=lambda i: scores[i-1])
            or checkpoint.get('best_metric') != scores[best_epoch-1]
            or (checkpoint['kind'] == 'best' and best_epoch != epoch)):
        raise ValueError('Invalid best checkpoint history')
    return checkpoint


@dataclass(frozen=True)
class LoadedModel:
    model: NumericCTCNet
    metadata: dict


def load_model_from_checkpoint(path: str | Path, *, device='auto') -> LoadedModel:
    checkpoint = read_checkpoint(path)
    model = NumericCTCNet()
    model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(select_device(device)).eval()
    metadata = {key: value for key, value in checkpoint.items()
                if key not in ('model_state', 'optimizer_state', 'scheduler_state')}
    return LoadedModel(model, metadata)
