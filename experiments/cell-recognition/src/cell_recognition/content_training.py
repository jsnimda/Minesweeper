"""RGB-only content supervision over adaptive, resolution-bucketed boards."""

from dataclasses import InitVar, dataclass
import math
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from .config import _validate_splits, _validate_training_limits, _validate_training_settings
from .data import TorchBoardDataset, make_board_loader
from .data.native import NativeBoardBatch, NativeBoardDataset, prepare_native_batch
from .data.sampler import DEFAULT_CELL_BUDGET, DEFAULT_SEED
from .labels import DEDICATED_CLASSES, DEDICATED_CONTENT, VISIBLE_CLASSES, dedicated_targets
from ._progress import batches, resolution
from .training import _check_gradients

ARCHITECTURE = "adaptive-content-net-v1"


@dataclass(frozen=True)
class ContentConfig:
    dataset_root: str
    run_dir: str
    architecture: str = ARCHITECTURE
    train_split: str = "train"
    validation_split: str = "val"
    test_split: str = "test"
    extraction_mode: str = "adaptive"
    extraction_method: str = "hybrid"
    cell_budget: int = DEFAULT_CELL_BUDGET
    epochs: int = 50
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    scheduler: str = "none"
    cosine_t_max: int = 50
    cosine_eta_min: float = 1e-5
    precision: str = "fp32"
    seed: int = DEFAULT_SEED
    sampling_seed: int = DEFAULT_SEED
    workers: int = 0
    train_shuffle: bool = True
    validation_shuffle: bool = False
    device: str = "auto"
    _resolve_paths: InitVar[bool] = True
    extraction_implementation: str = TORCH_EXTRACTOR
    atlas_root: str | None = None

    def __post_init__(self, _resolve_paths):
        if self.extraction_implementation not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
            raise ValueError("Invalid extraction implementation")
        if self.architecture != ARCHITECTURE:
            raise ValueError("Unknown content architecture")
        if self.test_split != "test" or self.validation_shuffle is not False:
            raise ValueError("Content evaluation requires fixed val and test sampling")
        if self.extraction_mode != "adaptive" or self.extraction_method not in ("hybrid", "fractional"):
            raise ValueError("Expected adaptive hybrid or fractional extraction")
        if type(self.sampling_seed) is not int or not 0 <= self.sampling_seed < 2**32:
            raise ValueError("Invalid sampling_seed")
        _validate_training_limits(self)
        _validate_splits(self)
        _validate_training_settings(self, _resolve_paths)
        if self.atlas_root is not None:
            if self.extraction_method != "hybrid" or self.train_split != "train":
                raise ValueError("Atlas training requires hybrid extraction and the train split")
            if _resolve_paths:
                root = Path(self.atlas_root).expanduser().resolve()
                if Path(self.run_dir).is_relative_to(root):
                    raise ValueError("Run directory must be outside the atlas dataset")
                object.__setattr__(self, "atlas_root", str(root))


def make_content_loader(source, config, *, training=False):
    if training and config.atlas_root is not None:
        from .data.atlases import make_atlas_loader
        return make_atlas_loader(source, config)
    dataset_type = NativeBoardDataset if config.extraction_implementation == TORCH_EXTRACTOR else TorchBoardDataset
    dataset = dataset_type(source, extraction_mode=config.extraction_mode,
                           extraction_method=config.extraction_method, allow_invalid=True)
    return make_board_loader(dataset, cell_budget=config.cell_budget, workers=config.workers,
                             shuffle=training and config.train_shuffle, seed=config.sampling_seed)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def board_content(metadata):
    return torch.from_numpy(dedicated_targets(metadata.visible, metadata.starting_markers).ravel()).long()


def batch_content(batch):
    """Atlas slots carry validated labels. Board batches carry canonical annotations."""
    if hasattr(batch, "metadata"):
        return torch.cat([board_content(board) for board in batch.metadata])
    return batch.content


def _metrics(confusion, states):
    classes = {}
    for index, name in enumerate(DEDICATED_CLASSES):
        support = int(confusion[index].sum())
        predicted = int(confusion[:, index].sum())
        correct = int(confusion[index, index])
        recall = _ratio(correct, support)
        classes[name] = dict(support=support, predicted=predicted, correct=correct,
                             accuracy=recall, recall=recall, precision=_ratio(correct, predicted),
                             f1=_ratio(2 * correct, support + predicted))
    # Average each metric over its defined classes only.
    macro = {}
    for metric in ("accuracy", "precision", "recall", "f1"):
        values = [row[metric] for row in classes.values() if row[metric] is not None]
        macro[metric] = _ratio(sum(values), len(values))

    def diagnostic(rows):
        support, correct = rows.sum(dim=0).tolist()
        return dict(support=support, correct=correct, accuracy=_ratio(correct, support))

    canonical = {name: diagnostic(states[i:i + 1]) for i, name in enumerate(VISIBLE_CLASSES)}
    canonical["revealed_digits"] = diagnostic(states[1:9])
    canonical["special_states"] = diagnostic(states[10:])
    return dict(accuracy=int(confusion.trace()) / int(confusion.sum()), classes=classes,
                macro=macro, confusion_matrix=confusion.tolist(), canonical=canonical)


def _epoch(model, loader, optimizer=None, description=None):
    training = optimizer is not None
    model.train(training)
    device = next(model.parameters()).device
    count = len(DEDICATED_CLASSES)
    confusion = torch.zeros(count, count, dtype=torch.long, device=device)
    states = torch.zeros(len(VISIBLE_CLASSES), 2, dtype=torch.long, device=device)
    loss_sum = excluded = updates = cells = 0
    with torch.set_grad_enabled(training), batches(loader, description, "cells") as update:
        for batch in loader:
            if isinstance(batch, NativeBoardBatch):
                batch = prepare_native_batch(batch, device)
            valid = batch.extraction_valid
            targets = batch_content(batch)[valid].to(device)
            size = targets.numel()
            excluded += valid.numel() - size
            if not size:
                if update:
                    update(resolution(batch.images), cells, loss_sum, int(confusion.trace()))
                continue
            if training:
                optimizer.zero_grad(set_to_none=True)
            images = batch.images.to(device)
            if size != valid.numel():
                indices = valid.nonzero().flatten().to(device)
                images = images.index_select(0, indices)
            logits = model(images)
            loss = cross_entropy(logits, targets)
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Nonfinite content loss")
            if training:
                loss.backward()
                _check_gradients(model)
                optimizer.step()
                updates += 1
            loss_sum += value * size
            cells += size
            predicted = logits.detach().argmax(dim=1)
            correct = (targets == predicted).long()
            confusion.view(-1).scatter_add_(0, targets * count + predicted, torch.ones_like(targets))
            visible = batch.visible[valid].to(device)
            states[:, 0].scatter_add_(0, visible, torch.ones_like(visible))
            states[:, 1].scatter_add_(0, visible, correct)
            if update:
                update(resolution(batch.images), cells, loss_sum, int(confusion.trace()))
    if not cells:
        raise ValueError(f"No supervised content cells in split ({excluded} excluded)")
    return dict(content_mapping=DEDICATED_CONTENT, loss=loss_sum / cells, cells=cells, excluded=excluded, updates=updates,
                **_metrics(confusion.cpu(), states.cpu()))


def train_content_epoch(model, loader, optimizer, config, epoch, *, description=None):
    """Train a one-based epoch using the board sampler's zero-based order."""
    if type(epoch) is not int or epoch < 1:
        raise ValueError("Expected a positive epoch")
    loader.batch_sampler.set_epoch(epoch - 1)
    return _epoch(model, loader, optimizer, description)


def evaluate_content(model, loader, config, *, description=None):
    loader.batch_sampler.set_epoch(0)
    return _epoch(model, loader, description=description)
