"""FP32 training and evaluation for the independent visible-state classifier."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import math
import random

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer

from .data import PackedBoardBatch, TorchBoardDataset
from .data.sampler import DEFAULT_SEED
from .labels import VISIBLE_CLASSES
from .metrics import BoardMetrics, BoardResult, ClassificationMetrics, VisibleMetricsAccumulator


def select_device(requested: str | torch.device) -> torch.device:
    """Resolve auto as CUDA, MPS, then CPU; validate explicit device requests."""
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if device.type not in ("cpu", "mps", "cuda"):
        raise ValueError(f"Expected an explicit CPU, MPS, or CUDA device, got {device}")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but PyTorch reports it unavailable")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but PyTorch reports it unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} is unavailable")
    return device


def seed_training(seed: int = DEFAULT_SEED) -> None:
    """Seed before creating the model. Identical seeds need not match across devices."""
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_optimizer(
    model: nn.Module, *, learning_rate: float = 0.001, weight_decay: float = 0.0001,
) -> AdamW:
    """Create the baseline AdamW optimizer after moving the model to its device."""
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be nonnegative and finite")
    return AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)


@dataclass(frozen=True)
class VisibleLoss:
    loss_sum: Tensor
    supervised_cells: int

    @property
    def mean(self) -> Tensor:
        return self.loss_sum / self.supervised_cells


def visible_cross_entropy(logits: Tensor, targets: Tensor, extraction_valid: Tensor) -> VisibleLoss:
    """Sum unweighted cross-entropy over extraction-valid cells.

    Targets and masks may stay on CPU until valid cells have been selected.
    An empty supervised selection is an error.
    """
    classes = len(VISIBLE_CLASSES)
    if logits.ndim != 2 or logits.shape[1] != classes or logits.dtype != torch.float32:
        raise ValueError(f"Expected float32 visible logits with shape (N, {classes})")
    cells = logits.shape[0]
    if targets.shape != (cells,) or targets.dtype != torch.int64:
        raise ValueError("Expected int64 visible targets with shape (N,)")
    if extraction_valid.shape != (cells,) or extraction_valid.dtype != torch.bool:
        raise ValueError("Expected a bool extraction-valid mask with shape (N,)")

    valid_indices = extraction_valid.nonzero(as_tuple=True)[0]
    count = valid_indices.numel()
    if not count:
        raise ValueError("Batch has no extraction-valid visible targets")
    if count != cells:
        targets = targets.index_select(0, valid_indices.to(targets.device))
        logits = logits.index_select(0, valid_indices.to(logits.device))
    if ((targets < 0) | (targets >= classes)).any().item():
        raise ValueError("Extraction-valid visible targets must be canonical class IDs")
    loss_sum = F.cross_entropy(logits, targets.to(logits.device), reduction="sum")
    return VisibleLoss(loss_sum, count)


@dataclass(frozen=True)
class EpochMetrics:
    loss_sum: float
    supervised_cells: int
    num_boards: int
    num_batches: int
    optimizer_updates: int
    last_step_loss: float | None
    classification: ClassificationMetrics
    board_metrics: BoardMetrics
    board_results: tuple[BoardResult, ...]
    strata: dict[str, dict[str, BoardMetrics]]

    @property
    def mean_loss(self) -> float:
        """Epoch mean over supervised cells, weighted by valid-cell count."""
        return self.loss_sum / self.supervised_cells


def _check_gradients(model: nn.Module) -> None:
    finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if not finite:
        raise FloatingPointError("No model gradients before optimizer step")
    if not torch.stack(finite).all().item():
        raise FloatingPointError("Nonfinite gradients before optimizer step")


def _run_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    device: torch.device,
    optimizer: Optimizer | None,
    epoch: int,
) -> EpochMetrics:
    training = optimizer is not None
    mode = "training" if training else "evaluation"
    model.train(training)
    metrics = VisibleMetricsAccumulator(record_boards=not training)
    count = supervised_cells = updates = 0
    loss_sum = 0.0
    last_step_loss = None

    for count, batch in enumerate(batches, start=1):
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        logits = model(batch.images.to(device))
        try:
            loss = visible_cross_entropy(logits, batch.visible, batch.extraction_valid)
            batch_sum, finite_logits = torch.stack((
                loss.loss_sum.detach(), torch.isfinite(logits.detach()).all().to(logits.dtype),
            )).tolist()
            if not finite_logits or not math.isfinite(batch_sum):
                raise FloatingPointError("Nonfinite logits or visible loss")
            if optimizer is not None:
                loss.mean.backward()
                _check_gradients(model)
                optimizer.step()
                updates += 1
                last_step_loss = batch_sum / loss.supervised_cells
        except (ValueError, FloatingPointError) as exc:
            samples = ", ".join(f"{m.split}/{m.sample_id}" for m in batch.metadata)
            raise type(exc)(f"{exc} in {mode} epoch {epoch}, batch {count} ({samples})") from exc

        metrics.update(batch, logits.detach().argmax(dim=1).cpu())
        loss_sum += batch_sum
        supervised_cells += loss.supervised_cells

    if not count:
        raise ValueError(f"No batches in {mode} epoch {epoch}")
    boards = metrics.board_metrics()
    return EpochMetrics(
        loss_sum, supervised_cells, boards.boards, count, updates, last_step_loss,
        metrics.classification(), boards, metrics.board_results(), metrics.stratified(),
    )


def train_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    optimizer: Optimizer,
    *,
    device: str | torch.device,
    epoch: int = 1,
) -> EpochMetrics:
    """Update a model already on device, using mean valid-cell loss per batch.

    Optimizer updates use separate batch means. Unequal batch sizes therefore
    need not weight every cell equally across updates.
    """
    with torch.enable_grad():
        return _run_epoch(model, batches, select_device(device), optimizer, epoch)


def evaluate_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    *,
    device: str | torch.device,
    epoch: int = 1,
) -> EpochMetrics:
    """Evaluate batches in loader order. Retain board identities and scalar counts."""
    with torch.inference_mode():
        return _run_epoch(model, batches, select_device(device), None, epoch)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train: EpochMetrics
    validation: EpochMetrics


def fit(
    model: nn.Module,
    train_loader: Iterable[PackedBoardBatch],
    validation_loader: Iterable[PackedBoardBatch],
    *,
    device: str | torch.device,
    epochs: int = 50,
    optimizer: Optimizer | None = None,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    progress: Callable[[str], None] | None = print,
) -> tuple[EpochRecord, ...]:
    """Train and validate a model already on device. Seed before constructing it.

    Pass re-iterable loaders. A supplied optimizer owns its settings. A batch
    sampler with set_epoch receives zero-based epochs before each training pass.
    """
    return tuple(iter_fit_epochs(
        model, train_loader, validation_loader, device=device, epochs=epochs,
        optimizer=optimizer, learning_rate=learning_rate, weight_decay=weight_decay,
        progress=progress,
    ))


def iter_fit_epochs(
    model: nn.Module,
    train_loader: Iterable[PackedBoardBatch],
    validation_loader: Iterable[PackedBoardBatch],
    *,
    device: str | torch.device,
    epochs: int = 50,
    completed_epochs: int = 0,
    optimizer: Optimizer | None = None,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    progress: Callable[[str], None] | None = print,
) -> Iterator[EpochRecord]:
    """Yield completed train/validation pairs with absolute epoch numbering."""
    if type(epochs) is not int or epochs <= 0:
        raise ValueError("epochs must be a positive integer")
    if type(completed_epochs) is not int or not 0 <= completed_epochs <= epochs:
        raise ValueError("completed_epochs must be between zero and the epoch target")
    if completed_epochs and optimizer is None:
        raise ValueError("Continuing an epoch sequence requires the existing optimizer")
    validation_dataset = getattr(validation_loader, "dataset", None)
    if isinstance(validation_dataset, TorchBoardDataset) and validation_dataset.dataset.split == "test":
        raise ValueError("Use evaluate_epoch separately for the test split")
    device = select_device(device)
    if optimizer is None:
        optimizer = make_optimizer(model, learning_rate=learning_rate, weight_decay=weight_decay)
    set_epoch = getattr(getattr(train_loader, "batch_sampler", None), "set_epoch", None)
    for epoch in range(completed_epochs + 1, epochs + 1):
        if set_epoch is not None:
            set_epoch(epoch - 1)
        train = train_epoch(model, train_loader, optimizer, device=device, epoch=epoch)
        validation = evaluate_epoch(model, validation_loader, device=device, epoch=epoch)
        yield EpochRecord(epoch, train, validation)
        if progress is not None:
            progress(
                f"Epoch {epoch}/{epochs}  train loss {train.mean_loss:.4f}, "
                f"accuracy {train.classification.accuracy:.2%}, updates {train.optimizer_updates}  "
                f"validation loss {validation.mean_loss:.4f}, accuracy {validation.classification.accuracy:.2%}"
            )
