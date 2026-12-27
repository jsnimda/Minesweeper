"""Board-local binary surface supervision and fixed-pair evaluation."""

from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from statistics import mean, median

import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader

from .checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from .data.comparison import (
    DEFAULT_WEIGHTS, PairCategory, SamplingDiagnostics, SurfaceComparisonDataset,
    SurfacePairSampler,
)
from .data.sampler import DEFAULT_SEED
from .models import BoardConditionedComparison, DirectRGBComparison, SharedSpatialComparison
from ._progress import batches, resolution
from .training import _check_gradients

ARCHITECTURES = {
    "direct-rgb-comparison-v1": DirectRGBComparison,
    "shared-spatial-comparison-v1": SharedSpatialComparison,
    "board-conditioned-comparison-v1": BoardConditionedComparison,
}


@dataclass(frozen=True)
class ComparisonConfig:
    dataset_root: str | Path
    run_dir: str | Path
    architecture: str
    train_split: str = "train"
    validation_split: str = "val"
    test_split: str = "test"
    extraction_method: str = "hybrid"
    pair_budget: int = 64
    weights: tuple = DEFAULT_WEIGHTS
    seed: int = DEFAULT_SEED
    pair_seed: int = DEFAULT_SEED
    epochs: int = 50
    batch_size: int = 1
    workers: int = 0
    optimizer: str = "adamw"
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    scheduler: str = "none"
    cosine_t_max: int = 50
    cosine_eta_min: float = 1e-5
    device: str = "auto"
    precision: str = "fp32"
    context_dropout: float = 0.30
    threshold: float = 0.5
    extraction_implementation: str = TORCH_EXTRACTOR

    def __post_init__(self):
        if self.extraction_implementation not in (REFERENCE_EXTRACTOR, TORCH_EXTRACTOR):
            raise ValueError("Invalid extraction implementation")
        for name in ("dataset_root", "run_dir"):
            value = getattr(self, name)
            if not isinstance(value, (str, Path)) or not str(value).strip():
                raise ValueError(f"Invalid {name}")
            object.__setattr__(self, name, str(value))
        if self.architecture not in ARCHITECTURES:
            raise ValueError("Unknown comparison architecture")
        splits = (self.train_split, self.validation_split, self.test_split)
        if splits != ("train", "val", "test"):
            raise ValueError("Expected train, val and test splits in that order")
        if self.extraction_method not in ("hybrid", "fractional"):
            raise ValueError("Invalid adaptive extraction method")
        for name in ("epochs", "batch_size", "workers", "cosine_t_max", "seed", "pair_seed"):
            value = getattr(self, name)
            if type(value) is not int or value < (0 if name in ("workers", "seed", "pair_seed") else 1):
                raise ValueError(f"Invalid {name}")
        if max(self.seed, self.pair_seed) >= 2**32:
            raise ValueError("Seeds must be below 2**32")
        object.__setattr__(self, "weights", tuple(self.weights))
        SurfacePairSampler(self.pair_budget, self.weights, self.pair_seed)
        if self.optimizer != "adamw" or self.precision != "fp32" or self.scheduler not in ("none", "cosine"):
            raise ValueError("Expected AdamW, fp32 and none or cosine scheduler")
        for name in ("learning_rate", "weight_decay", "cosine_eta_min", "context_dropout", "threshold"):
            value = getattr(self, name)
            if type(value) not in (float, int) or not isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if not self.learning_rate or self.cosine_eta_min > self.learning_rate and self.scheduler == "cosine":
            raise ValueError("Invalid learning rate range")
        if max(self.threshold, self.context_dropout) > 1:
            raise ValueError("Threshold and context dropout must be in [0, 1]")
        if self.device != "auto" and torch.device(self.device).type not in ("cpu", "cuda", "mps"):
            raise ValueError("Invalid device")


def make_comparison_loader(source, config, *, training=False):
    dataset = SurfaceComparisonDataset(
        source, budget=config.pair_budget, weights=config.weights, seed=config.pair_seed,
        extraction_method=config.extraction_method, native=config.extraction_implementation == TORCH_EXTRACTOR,
    )
    return DataLoader(
        dataset, batch_size=config.batch_size, shuffle=training, collate_fn=list,
        num_workers=config.workers, persistent_workers=False,
        generator=torch.Generator().manual_seed(config.seed),
    )


def _forward(model, sample, device, context, reverse_count=0, *, both=False):
    board = sample.prepare(device)
    images = board.images.to(device)
    indices = sample.pair_indices
    if reverse_count:
        indices = torch.cat((indices, indices[:reverse_count].flip(1)))
    if isinstance(model, DirectRGBComparison):
        first, second = indices.to(device).T
        return model(images[first], images[second])

    # Compute the inverse on CPU for consistent indexing across accelerators.
    unique, inverse = torch.unique(indices, return_inverse=True)
    maps = model.encode_cells(images[unique.to(device)])
    first, second = inverse.to(device).T
    if isinstance(model, BoardConditionedComparison):
        features = None
        if context:
            features = model.encode_board(
                images, board.rows, board.columns, board.extraction_valid.to(device),
            )
        left, right = maps[first], maps[second]
        if both:
            pairs = model.encode_pairs(left, right)
            return model.classify_pairs(pairs, features), model.classify_pairs(pairs)
        return model.compare_encoded(left, right, features)
    return model.compare_encoded(maps[first], maps[second])


def _sampling(stats):
    result = vars(stats).copy()
    for field in ("counts", "missing", "exhausted"):
        result[field] = {category.name: result[field][category] for category in PairCategory}
    return result


def _require_pairs(stats, split):
    if not stats.actual:
        raise ValueError(f"No supervised pairs in {split} split")


def _resolution(batch):
    def size(sample):
        if sample.native is None:
            return resolution(sample.board.images)
        board = sample.native.boards[0]
        return f"{board.output_height}×{board.output_width}"

    return "/".join(sorted({size(sample) for sample in batch})) or "n/a"


def train_comparison_epoch(model, loader, optimizer, config, epoch, *, description=None):
    """Consume one complete iterator before advancing the shared epoch again."""
    loader.dataset.set_epoch(epoch)
    model.train()
    device = next(model.parameters()).device
    stats = SamplingDiagnostics()
    total_loss = 0.0
    updates = empty_batches = present = absent = 0
    total_correct = 0
    with batches(loader, description, "pairs") as update:
        for batch in loader:
            losses = []
            correct = []
            for sample in batch:
                stats.update(sample)
                if not len(sample.targets):
                    continue
                context = False
                if isinstance(model, BoardConditionedComparison):
                    context = torch.rand(()).item() >= config.context_dropout
                    present += int(context)
                    absent += int(not context)
                logits = _forward(model, sample, device, context)
                targets = sample.targets.to(device=device, dtype=torch.float32)
                losses.append(binary_cross_entropy_with_logits(logits, targets, reduction="sum"))
                if update:
                    correct.append(((logits.detach().sigmoid() >= config.threshold) == targets).sum())
            if not losses:
                empty_batches += 1
                if update:
                    update(_resolution(batch), stats.actual, total_loss, total_correct)
                continue
            count = sum(len(sample.targets) for sample in batch)
            loss = torch.stack(losses).sum()
            value = loss.item()
            if not isfinite(value):
                raise FloatingPointError("Nonfinite comparison loss")
            optimizer.zero_grad(set_to_none=True)
            (loss / count).backward()
            _check_gradients(model)
            optimizer.step()
            updates += 1
            total_loss += value
            if update:
                total_correct += torch.stack(correct).sum().item()
                update(_resolution(batch), stats.actual, total_loss, total_correct)
    _require_pairs(stats, "training")
    return dict(loss=total_loss / stats.actual, sampling=_sampling(stats), updates=updates,
                empty_batches=empty_batches, context_present=present, context_absent=absent)


class _Metrics:
    def __init__(self):
        self.confusion = [0] * 4
        self.accuracies = []
        self.loss = 0.0
        self.correct = [0] * len(PairCategory)
        self.category_loss = [0.0] * len(PairCategory)
        self.direction_count = self.disagreements = 0
        self.direction_delta = 0.0

    def add(self, sample, logits, threshold):
        n = len(sample.targets)
        targets = sample.targets.float()
        scores = logits[:n].float()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Nonfinite comparison logits")
        losses = binary_cross_entropy_with_logits(scores, targets, reduction="none")
        probabilities = scores.sigmoid()
        predicted = probabilities >= threshold
        correct = predicted == targets
        for i, count in enumerate(torch.bincount(2 * targets.long() + predicted, minlength=4)):
            self.confusion[i] += int(count)
        self.accuracies.append(int(correct.sum()) / n)
        self.loss += losses.sum().item()
        for category in PairCategory:
            mask = sample.categories == category
            self.correct[category] += int(correct[mask].sum())
            self.category_loss[category] += losses[mask].sum().item()
        reverse = logits[n:].sigmoid()
        k = len(reverse)
        self.direction_count += k
        self.disagreements += int(((reverse >= threshold) != predicted[:k]).sum())
        self.direction_delta += (reverse - probabilities[:k]).abs().sum().item()

    def summary(self, stats):
        tn, fp, fn, tp = self.confusion
        positive = tp / (tp + fn) if tp + fn else None
        negative = tn / (tn + fp) if tn + fp else None
        categories = {}
        for category in PairCategory:
            n = stats.counts[category]
            categories[category.name] = dict(
                pairs=n, fraction=n / stats.actual,
                accuracy=self.correct[category] / n if n else None,
                loss=self.category_loss[category] / n if n else None,
            )
        return dict(
            loss=self.loss / stats.actual, accuracy=(tp + tn) / stats.actual,
            tp=tp, tn=tn, fp=fp, fn=fn, positive_recall=positive, negative_recall=negative,
            balanced_accuracy=mean((positive, negative)) if None not in (positive, negative) else None,
            categories=categories, board_mean=mean(self.accuracies), board_median=median(self.accuracies),
            board_min=min(self.accuracies), board_max=max(self.accuracies),
            all_correct_boards=self.accuracies.count(1.0),
            direction_pairs=self.direction_count, direction_disagreements=self.disagreements,
            direction_mean_absolute_delta=self.direction_delta / self.direction_count,
        )


@torch.no_grad()
def evaluate_comparison(model, loader, config, *, description=None):
    """Use epoch zero and reverse up to four sampled pairs per supervised board."""
    loader.dataset.set_epoch(0)
    model.eval()
    device = next(model.parameters()).device
    stats = SamplingDiagnostics()
    primary = _Metrics()
    fallback = _Metrics() if isinstance(model, BoardConditionedComparison) else None
    if description and fallback is not None:
        description += " (context)"
    with batches(loader, description, "pairs") as update:
        for batch in loader:
            for sample in batch:
                stats.update(sample)
                n = len(sample.targets)
                if not n:
                    continue
                if fallback is not None:
                    logits, free = _forward(model, sample, device, True, min(n, 4), both=True)
                    fallback.add(sample, free.cpu(), config.threshold)
                else:
                    logits = _forward(model, sample, device, False, min(n, 4))
                primary.add(sample, logits.cpu(), config.threshold)
            if update:
                correct = primary.confusion[0] + primary.confusion[3]
                update(_resolution(batch), stats.actual, primary.loss, correct, fallback)
    _require_pairs(stats, "evaluation")
    return dict(sampling=_sampling(stats), primary=primary.summary(stats),
                context_free=fallback.summary(stats) if fallback is not None else None)
