"""FP32 training and evaluation for the independent visible-state classifier."""

from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
import math
import random
from time import perf_counter

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.optim import AdamW, Optimizer
from tqdm.auto import tqdm

from .data import NativeBoardBatch, PackedBoardBatch, TorchBoardDataset, prepare_native_batch
from .data.sampler import DEFAULT_SEED
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES, valid_surface_content_pairs
from .decoding import decode_visible
from .losses import dual_head_cross_entropy
from .models.dual_head import DualHeadOutput
from .models.board_context import BoardContextNet
from .models.adaptive_surface_film import AdaptiveSurfaceFiLMNet
from .models.adaptive_surface_proto import AdaptiveSurfaceProtoNet
from .prototype_training import CurriculumConfig, training_forward
from .prototype_losses import PrototypeLossWeights
from .evaluation_performance import EvaluationTimings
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
    loss_sum: float | None
    supervised_cells: int
    num_boards: int
    num_batches: int
    optimizer_updates: int
    last_step_loss: float | None
    classification: ClassificationMetrics
    board_metrics: BoardMetrics
    board_results: tuple[BoardResult, ...]
    strata: dict[str, dict[str, BoardMetrics]]
    dual: "DualHeadMetrics | None" = None
    prototype: dict | None = None

    @property
    def visible_nll(self) -> float:
        return self.dual.visible_nll if self.dual is not None else self.loss_sum / self.supervised_cells

    @property
    def mean_loss(self) -> float:
        """ProtoNet update-mean objective, otherwise the existing classification mean."""
        if self.prototype is not None:
            return self.prototype["optimization_objective"]["mean"]
        return self.dual.combined_objective if self.dual is not None else self.loss_sum / self.supervised_cells


@dataclass(frozen=True)
class DualHeadMetrics:
    surface_loss_sum: float
    surface_count: int
    surface_loss: float | None
    surface_accuracy: float | None
    surface_confusion: tuple[tuple[int, ...], ...]
    content_loss_sum: float
    content_count: int
    content_loss: float
    content_accuracy: float
    content_confusion: tuple[tuple[int, ...], ...]
    combined_objective: float
    visible_nll: float
    mean_invalid_mass: float
    incompatible_argmax_fraction: float


@dataclass(frozen=True)
class DetailedPredictions:
    """Packed cell predictions; use batch.reconstruct_board for board axes and masks."""
    visible: Tensor
    surface: Tensor | None = None
    content: Tensor | None = None
    invalid_mass: Tensor | None = None
    confidence: Tensor | None = None


def _forward_batch(model: nn.Module, batch: PackedBoardBatch, device: torch.device) -> Tensor | DualHeadOutput:
    """Use complete packed boards for context models; pass no supervision to the model."""
    images = batch.images.to(device)
    if isinstance(model, AdaptiveSurfaceProtoNet):
        output = model(images, batch.board_offsets, batch.extraction_valid)
        return DualHeadOutput(output.surface_logits, output.content_logits)
    if isinstance(model, (BoardContextNet, AdaptiveSurfaceFiLMNet)):
        return model(images, batch.board_offsets, batch.extraction_valid)
    return model(images)


def detailed_predictions(model: nn.Module, batch: PackedBoardBatch, *, device: str | torch.device) -> DetailedPredictions:
    """Run one explicit packed batch without retaining full-dataset predictions."""
    with torch.inference_mode():
        if isinstance(batch, NativeBoardBatch):
            batch = prepare_native_batch(batch, select_device(device))
        output = _forward_batch(model, batch, select_device(device))
        if isinstance(output, DualHeadOutput):
            decoded = decode_visible(output)
            return DetailedPredictions(decoded.visible_predictions.cpu(), output.surface_logits.argmax(-1).cpu(),
                                       output.content_logits.argmax(-1).cpu(), decoded.invalid_mass.cpu())
        return DetailedPredictions(output.argmax(-1).cpu())


def _check_gradients(model: nn.Module) -> None:
    finite = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
    if not finite:
        raise FloatingPointError("No model gradients before optimizer step")
    if not torch.stack(finite).all().item():
        raise FloatingPointError("Nonfinite gradients before optimizer step")


def _batch_total(batches: Iterable[PackedBoardBatch]) -> int | None:
    try:
        return len(batches)
    except TypeError:
        return None


def _run_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    device: torch.device,
    optimizer: Optimizer | None,
    epoch: int,
    predictions_callback: Callable[[PackedBoardBatch, Tensor], None] | None = None,
    progress_bar=None,
    detailed_callback: Callable[[PackedBoardBatch, DetailedPredictions], None] | None = None,
    timings: EvaluationTimings | None = None,
    prototype_settings: dict | None = None,
    prototype_total_epochs: int | None = None,
    prototype_seed: int = DEFAULT_SEED,
) -> EpochMetrics:
    training = optimizer is not None
    if training and isinstance(model, AdaptiveSurfaceProtoNet) and prototype_total_epochs is None:
        raise ValueError("ProtoNet training requires the total curriculum epochs")
    mode = "training" if training else "evaluation"
    model.train(training)
    metrics = VisibleMetricsAccumulator(record_boards=not training)
    count = supervised_cells = updates = 0
    loss_sum = surface_sum = content_sum = nll_sum = invalid_sum = 0.0
    surface_count = content_count = incompatible_count = 0
    surface_confusion = np.zeros((len(SURFACE_CLASSES), len(SURFACE_CLASSES)), dtype=np.int64)
    content_confusion = np.zeros((len(CONTENT_CLASSES), len(CONTENT_CLASSES)), dtype=np.int64)
    compatible = np.zeros((len(SURFACE_CLASSES), len(CONTENT_CLASSES)), dtype=bool)
    for pairs in valid_surface_content_pairs():
        for surface_id, content_id in pairs:
            compatible[surface_id, content_id] = True
    is_dual = None
    last_step_loss = None
    started = perf_counter() if progress_bar is not None else 0.0
    processed_cells = 0
    proto_report = None
    prototype_objective_sum = 0.0

    if timings is not None:
        timings.start_loading()
    for count, batch in enumerate(batches, start=1):
        if timings is not None:
            timings.mark("loader_wait")
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        try:
            if isinstance(batch, NativeBoardBatch):
                batch = prepare_native_batch(batch, device)
            if timings is not None:
                timings.mark("preparation")
            proto = None
            if training and isinstance(model, AdaptiveSurfaceProtoNet):
                settings = prototype_settings or {}
                proto = training_forward(
                    model, batch.images.to(device), batch.board_offsets, batch.extraction_valid,
                    batch.surface, batch.content, batch.surface_valid, epoch=epoch,
                    total_epochs=prototype_total_epochs,
                    seed=(prototype_seed * 1000000007 + epoch * 1000003 + count) % (2**63),
                    config=CurriculumConfig(**settings.get("curriculum", {})),
                    weights=PrototypeLossWeights(**settings.get("weights", {})),
                    max_pairs_per_board=settings.get("max_pairs_per_board", 128),
                    metric_margin=settings.get("metric_margin", 1.0),
                    supervision_strategy=settings.get("supervision_strategy", "sampled_pairs"),
                    reference_limit=settings.get("reference_limit", 32),
                    consistency_weight=settings.get("consistency_weight", 1.0))
                output = DualHeadOutput(proto.output.surface_logits, proto.output.content_logits)
                if proto_report is None:
                    proto_report = {"supervision_strategy": settings.get("supervision_strategy", "sampled_pairs"),
                                    "phase": proto.phase.phase, "predicted_boards": 0, "assisted_boards": 0,
                                    "group_removed": [0, 0, 0], "singleton": [0, 0, 0],
                                    "dropped_count": [0, 0, 0], "incorrect_digit_added": 0,
                                    "blank_contaminated": [0, 0], "blank_usable_boards": [0, 0],
                                    "blank_comparison_cells": [0, 0], "digit_comparison_cells": 0,
                                    "all_blank_eligible_boards": 0, "all_blank_affected_cells": 0,
                                    "losses": {name: {"sum": 0.0, "count": 0} for name in
                                               ("content", "pass1_surface", "pass2_surface", "local_surface", "relation", "metric")}}
                    if proto_report["supervision_strategy"] == "direct_prototypes":
                        for name in ("cell_relation", "consistency"):
                            proto_report["losses"][name] = {"sum": 0.0, "count": 0}
                    for name in (("cell_relation", "consistency", "relation") if proto_report["supervision_strategy"] == "direct_prototypes" else ("relation",)):
                        proto_report["losses"][name].update(mean_sum=0.0, positive_count=0, negative_count=0)
                report = proto_report
                report["predicted_boards"] += int(proto.predicted_source.sum())
                report["assisted_boards"] += int((~proto.predicted_source).sum())
                for name in ("group_removed", "singleton", "dropped_count", "blank_contaminated"):
                    report[name] = [a + int(b) for a, b in zip(report[name], getattr(proto.perturbations, name).sum(0))]
                report["incorrect_digit_added"] += int(proto.perturbations.incorrect_digit_added.sum())
                report["blank_usable_boards"] = [a + int(b) for a, b in zip(report["blank_usable_boards"], proto.output.blank_prototype_available.sum(0))]
                report["blank_comparison_cells"] = [a + int(b) for a, b in zip(report["blank_comparison_cells"], proto.output.blank_comparison_available.sum(0))]
                report["digit_comparison_cells"] += int(proto.output.comparison_available.sum())
                report["all_blank_eligible_boards"] += int(proto.output.all_blank_eligible.sum())
                sizes = batch.board_offsets[1:] - batch.board_offsets[:-1]
                report["all_blank_affected_cells"] += int(sizes.to(proto.output.all_blank_eligible.device)[proto.output.all_blank_eligible].sum())
                for name, aggregate in report["losses"].items():
                    component = getattr(proto.losses, name)
                    aggregate["sum"] += component.sum.detach().item()
                    aggregate["count"] += component.count
                    if "mean_sum" in aggregate:
                        aggregate["mean_sum"] += component.mean.detach().item() if component.mean is not None else 0.0
                if report["supervision_strategy"] == "direct_prototypes":
                    for name, targets, mask in (("cell_relation", proto.losses.cell_targets, proto.losses.cell_valid),
                                                ("consistency", proto.losses.consistency_targets, proto.losses.consistency_valid)):
                        positives = int((targets & mask).sum().item())
                        report["losses"][name]["positive_count"] += positives
                        report["losses"][name]["negative_count"] += int(mask.sum().item()) - positives
                    for field in ("positive_count", "negative_count"):
                        report["losses"]["relation"][field] = sum(report["losses"][name][field] for name in ("cell_relation", "consistency"))
                else:
                    positives = int(proto.losses.relation_targets.sum().item())
                    report["losses"]["relation"]["positive_count"] += positives
                    report["losses"]["relation"]["negative_count"] += proto.losses.relation.count - positives
            else:
                output = _forward_batch(model, batch, device)
            if timings is not None:
                timings.mark("model_forward")
            dual = isinstance(output, DualHeadOutput)
            if is_dual is not None and dual != is_dual:
                raise ValueError("Model changed output type within an epoch")
            is_dual = dual
            logits = tuple(output) if dual else (output,)
            if not all(torch.isfinite(x.detach()).all().item() for x in logits):
                raise FloatingPointError("Nonfinite logits or visible loss")
            if dual:
                loss = dual_head_cross_entropy(output, batch.surface, batch.content,
                                               batch.surface_valid, batch.extraction_valid)
                values = (loss.loss, loss.surface_loss_sum, loss.content_loss_sum)
                if not all(torch.isfinite(x.detach()).all().item() for x in values):
                    raise FloatingPointError("Nonfinite dual-head loss")
                objective = proto.losses.loss if proto is not None else loss.loss
                if not torch.isfinite(objective.detach()).item():
                    raise FloatingPointError("Nonfinite training objective")
                if timings is not None:
                    timings.mark("loss_and_checks")
                with torch.no_grad():
                    decoded = decode_visible(DualHeadOutput(*(x.detach() for x in output)))
                    if timings is not None:
                        timings.mark("decoding_and_transfer")
                    valid = batch.extraction_valid.to(device)
                    targets = batch.visible.to(device)[valid]
                    if ((targets < 0) | (targets >= len(VISIBLE_CLASSES))).any().item():
                        raise ValueError("Extraction-valid visible targets must be canonical class IDs")
                    nll = -decoded.conditional_visible_log_probabilities[valid].gather(1, targets[:, None]).sum()
                    invalid = decoded.invalid_mass[valid].sum()
                    if not torch.isfinite(nll).item() or not torch.isfinite(invalid).item():
                        raise FloatingPointError("Nonfinite visible NLL or invalid mass")
                    nll_sum += nll.item()
                    invalid_sum += invalid.item()
                    if timings is not None:
                        timings.mark("loss_and_checks")
                    predictions = decoded.visible_predictions.cpu()
                    sp = output.surface_logits.detach().argmax(-1).cpu().numpy()
                    cp = output.content_logits.detach().argmax(-1).cpu().numpy()
                    if timings is not None:
                        timings.mark("decoding_and_transfer")
                    cv = batch.extraction_valid.cpu().numpy()
                    sv = cv & batch.surface_valid.cpu().numpy()
                    st, ct = batch.surface.cpu().numpy(), batch.content.cpu().numpy()
                    np.add.at(surface_confusion, (st[sv], sp[sv]), 1)
                    np.add.at(content_confusion, (ct[cv], cp[cv]), 1)
                    incompatible_count += int((~compatible[sp[cv], cp[cv]]).sum())
                surface_sum += loss.surface_loss_sum.detach().item()
                content_sum += loss.content_loss_sum.detach().item()
                surface_count += loss.surface_count
                content_count += loss.content_count
                supervised_cells += loss.content_count
                if timings is not None:
                    timings.mark("metrics")
            else:
                loss = visible_cross_entropy(output, batch.visible, batch.extraction_valid)
                batch_sum = loss.loss_sum.detach().item()
                if not math.isfinite(batch_sum):
                    raise FloatingPointError("Nonfinite logits or visible loss")
                objective = loss.mean
                if timings is not None:
                    timings.mark("loss_and_checks")
                predictions = output.detach().argmax(dim=1).cpu()
                if timings is not None:
                    timings.mark("decoding_and_transfer")
                loss_sum += batch_sum
                supervised_cells += loss.supervised_cells
            if optimizer is not None:
                objective.backward()
                _check_gradients(model)
                optimizer.step()
                updates += 1
                last_step_loss = objective.detach().item() if dual else batch_sum / loss.supervised_cells
                if proto is not None:
                    prototype_objective_sum += last_step_loss
            metrics.update(batch, predictions)
            if timings is not None:
                timings.mark("metrics")
            if progress_bar is not None:
                processed_cells += batch.num_cells
                elapsed = perf_counter() - started
                board_totals = metrics.board_metrics()
                running_loss = ((surface_sum / surface_count if surface_count else 0.0)
                                + content_sum / content_count if dual else loss_sum / supervised_cells)
                if proto is not None:
                    running_loss = prototype_objective_sum / updates
                progress_bar.set_postfix(
                    objective=f"{running_loss:.4f}", accuracy=f"{board_totals.cell_accuracy:.2%}",
                    cells_per_s=f"{processed_cells / elapsed:.1f}" if elapsed > 0 else "n/a",
                    resolution=f"{batch.images.shape[-2]}×{batch.images.shape[-1]}",
                    refresh=False,
                )
                progress_bar.update(1)
            if timings is not None:
                timings.mark("other")
            if predictions_callback is not None:
                predictions_callback(batch, predictions)
            if detailed_callback is not None:
                if dual:
                    confidence = decoded.conditional_visible_probabilities.gather(
                        1, decoded.visible_predictions[:, None],
                    ).squeeze(1).to(dtype=torch.float32).cpu()
                    details = DetailedPredictions(
                        predictions, torch.from_numpy(sp), torch.from_numpy(cp),
                        decoded.invalid_mass.to(dtype=torch.float32).cpu(), confidence,
                    )
                else:
                    confidence = output.detach().softmax(dim=1).gather(
                        1, predictions.to(output.device)[:, None],
                    ).squeeze(1).cpu()
                    details = DetailedPredictions(predictions, confidence=confidence)
                detailed_callback(batch, details)
            if timings is not None:
                timings.mark("prediction_collection")
                timings.end_batch(batch)
        except (ValueError, FloatingPointError) as exc:
            samples = ", ".join(f"{m.split}/{m.sample_id}" for m in batch.metadata)
            raise type(exc)(f"{exc} in {mode} epoch {epoch}, batch {count} ({samples})") from exc

    if not count:
        raise ValueError(f"No batches in {mode} epoch {epoch}")
    diagnostic = None
    if is_dual:
        surface_mean = surface_sum / surface_count if surface_count else None
        content_mean = content_sum / content_count
        diagnostic = DualHeadMetrics(
            surface_sum, surface_count, surface_mean,
            float(surface_confusion.trace() / surface_count) if surface_count else None,
            tuple(tuple(int(x) for x in row) for row in surface_confusion),
            content_sum, content_count, content_mean, float(content_confusion.trace() / content_count),
            tuple(tuple(int(x) for x in row) for row in content_confusion),
            (surface_mean if surface_mean is not None else 0.0) + content_mean,
            nll_sum / content_count, invalid_sum / content_count, incompatible_count / content_count,
        )
        # A combined sum has no single denominator; component sums are in diagnostics.
        loss_sum = None
    boards = metrics.board_metrics()
    if proto_report is not None:
        proto_report["all_blank_bias"] = model.all_blank_bias.detach().item()
        proto_report["optimization_objective"] = {"sum": prototype_objective_sum, "count": updates,
                                                  "mean": prototype_objective_sum / updates}
        for aggregate in proto_report["losses"].values():
            if "mean_sum" in aggregate:
                # Relation components are balanced per update; their raw sums
                # and counts do not define the optimized mean.
                aggregate["mean"] = aggregate["mean_sum"] / updates if aggregate["count"] else None
                aggregate["mean_denominator"] = updates
            else:
                aggregate["mean"] = aggregate["sum"] / aggregate["count"] if aggregate["count"] else None
    return EpochMetrics(
        loss_sum, supervised_cells, boards.boards, count, updates, last_step_loss,
        metrics.classification(), boards, metrics.board_results(), metrics.stratified(), diagnostic, proto_report,
    )


def train_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    optimizer: Optimizer,
    *,
    device: str | torch.device,
    epoch: int = 1,
    total_epochs: int | None = None,
    prototype_settings: dict | None = None,
    prototype_seed: int = DEFAULT_SEED,
    curriculum_epochs: int | None = None,
) -> EpochMetrics:
    """Update a model already on device, using mean valid-cell loss per batch.

    Optimizer updates use separate batch means. Unequal batch sizes therefore
    need not weight every cell equally across updates.
    """
    with torch.enable_grad():
        if total_epochs is not None:
            with tqdm(total=_batch_total(batches), desc=f"train epoch {epoch}/{total_epochs}", unit="batch") as bar:
                return _run_epoch(model, batches, select_device(device), optimizer, epoch, progress_bar=bar,
                                  prototype_settings=prototype_settings, prototype_total_epochs=curriculum_epochs or total_epochs, prototype_seed=prototype_seed)
        return _run_epoch(model, batches, select_device(device), optimizer, epoch,
                          prototype_settings=prototype_settings, prototype_total_epochs=curriculum_epochs, prototype_seed=prototype_seed)


def evaluate_epoch(
    model: nn.Module,
    batches: Iterable[PackedBoardBatch],
    *,
    device: str | torch.device,
    epoch: int = 1,
    predictions_callback: Callable[[PackedBoardBatch, Tensor], None] | None = None,
    detailed_callback: Callable[[PackedBoardBatch, DetailedPredictions], None] | None = None,
    total_epochs: int | None = None,
    timings: EvaluationTimings | None = None,
) -> EpochMetrics:
    """Evaluate batches in loader order. Retain board identities and scalar counts."""
    with torch.inference_mode():
        if total_epochs is not None:
            with tqdm(total=_batch_total(batches), desc=f"validation epoch {epoch}/{total_epochs}", unit="batch") as bar:
                return _run_epoch(model, batches, select_device(device), None, epoch, predictions_callback, bar,
                                  detailed_callback, timings)
        return _run_epoch(model, batches, select_device(device), None, epoch, predictions_callback,
                          detailed_callback=detailed_callback, timings=timings)


@dataclass(frozen=True)
class EpochRecord:
    epoch: int
    train: EpochMetrics
    validation: EpochMetrics
    learning_rate: float = 0.001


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
    scheduler: torch.optim.lr_scheduler.CosineAnnealingLR | None = None,
    learning_rate: float = 0.001,
    weight_decay: float = 0.0001,
    progress: Callable[[str], None] | None = print,
    prototype_settings: dict | None = None,
    prototype_seed: int = DEFAULT_SEED,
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
        learning_rate_used = optimizer.param_groups[0]["lr"]
        started = perf_counter()
        bar_options = {"total_epochs": epochs} if progress is not None else {}
        if isinstance(model, AdaptiveSurfaceProtoNet):
            bar_options.update(curriculum_epochs=epochs, prototype_settings=prototype_settings, prototype_seed=prototype_seed)
        train = train_epoch(model, train_loader, optimizer, device=device, epoch=epoch, **bar_options)
        validation_options = {"total_epochs": epochs} if progress is not None else {}
        validation = evaluate_epoch(model, validation_loader, device=device, epoch=epoch, **validation_options)
        if scheduler is not None and scheduler.last_epoch < scheduler.T_max:
            scheduler.step()
        duration = perf_counter() - started
        if progress is not None:
            progress(
                f"Epoch {epoch}/{epochs}  train loss {train.mean_loss:.4f}, "
                f"accuracy {train.classification.accuracy:.2%}, updates {train.optimizer_updates}  "
                f"validation loss {validation.mean_loss:.4f}, accuracy {validation.classification.accuracy:.2%}  "
                f"lr {learning_rate_used:g}, duration {duration:.1f}s"
            )
        yield EpochRecord(epoch, train, validation, learning_rate_used)
