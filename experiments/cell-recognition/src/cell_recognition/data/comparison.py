"""Board-local surface comparisons with capacity-limited weighted sampling."""

from collections import Counter
from dataclasses import dataclass, field, replace
from enum import IntEnum
from fractions import Fraction
from math import isqrt
from random import Random

import torch
from torch import Tensor
from torch.utils.data import Dataset

from ..dataset.loader import BoardDataset
from ..labels import VISIBLE_CLASSES
from .native import NativeBoardBatch, NativeBoardDataset, collate_native_boards, single_board_cells
from .board import TorchBoardDataset, TorchBoardSample


class PairCategory(IntEnum):
    DIGIT_EMPTY = 0
    DIGIT_DIGIT = 1
    EMPTY_EMPTY = 2
    HIDDEN_HIDDEN = 3
    DIGIT_HIDDEN = 4
    EMPTY_HIDDEN = 5


DEFAULT_WEIGHTS = (9, 2, 2, 2, 9, 6)
_POSITIVE = tuple(PairCategory)[:4]
_NEGATIVE = tuple(PairCategory)[4:]
_EMPTY = VISIBLE_CLASSES.index("revealed_empty")
_FIRST_DIGIT = VISIBLE_CLASSES.index("one")
_LAST_DIGIT = VISIBLE_CLASSES.index("eight")
_HIDDEN = VISIBLE_CLASSES.index("hidden")


@dataclass(frozen=True)
class ComparisonSample:
    board: TorchBoardSample
    pair_indices: Tensor
    targets: Tensor
    categories: Tensor
    capacities: tuple[int, ...]
    requested: int
    native: NativeBoardBatch | None = None

    def prepare(self, device):
        if self.native is None:
            return self.board
        return single_board_cells(self.native, device)


def _allocate(budget, weights, capacities, rng):
    """Draw the target first, then a category within it, using exact credits."""
    counts = [0] * len(weights)
    target_weights = [sum(weights[c] for c in group) for group in (_POSITIVE, _NEGATIVE)]
    target_credit = [0, 0]
    category_credit = [0] * len(weights)

    def choose(active, credit, mass):
        for i in active:
            credit[i] += mass[i]
        best = max(credit[i] for i in active)
        chosen = rng.choice([i for i in active if credit[i] == best])
        credit[chosen] -= sum(mass[i] for i in active)
        return chosen

    for _ in range(budget):
        feasible = [
            [c for c in group if weights[c] and counts[c] < capacities[c]]
            for group in (_POSITIVE, _NEGATIVE)
        ]
        active = [i for i, options in enumerate(feasible) if options]
        if not active:
            break
        target = choose(active, target_credit, target_weights)
        category = choose(feasible[target], category_credit, weights)
        counts[category] += 1
    return counts


class SurfacePairSampler:
    """Weights follow PairCategory order. Disabled categories never fill shortages."""

    def __init__(self, budget=64, weights=DEFAULT_WEIGHTS, seed=0):
        if type(budget) is not int or budget <= 0 or type(seed) is not int:
            raise ValueError("Expected a positive integer budget and integer seed")
        masses = tuple(Fraction(str(w)) for w in weights)
        if len(masses) != len(PairCategory) or min(masses) < 0 or not sum(masses):
            raise ValueError("Expected six nonnegative weights with positive sum")
        self.weights = tuple(w / sum(masses) for w in masses)
        self.budget = budget
        self.seed = seed

    def sample(self, board: TorchBoardSample, epoch=0) -> ComparisonSample:
        meta = board.metadata
        training = meta.split == "train"
        identity = (self.seed, meta.split, meta.sample_id, meta.board_id, epoch if training else 0)
        rng = Random(repr(identity))
        visible = board.visible
        valid = board.extraction_valid

        def indices(mask):
            return (valid & mask).nonzero(as_tuple=True)[0].tolist()

        digit = indices((visible >= _FIRST_DIGIT) & (visible <= _LAST_DIGIT))
        empty = indices(visible == _EMPTY)
        hidden = indices(visible == _HIDDEN)
        groups = (
            (digit, empty), (digit, digit), (empty, empty), (hidden, hidden),
            (digit, hidden), (empty, hidden),
        )
        capacities = tuple(
            len(a) * (len(a) - 1) // 2 if a is b else len(a) * len(b)
            for a, b in groups
        )
        counts = _allocate(self.budget, self.weights, capacities, rng)
        pairs = []
        for category, (a, b) in enumerate(groups):
            for rank in rng.sample(range(capacities[category]), counts[category]):
                if a is b:
                    # Row i of the strict lower triangle starts at i*(i-1)/2.
                    i = (1 + isqrt(1 + 8 * rank)) // 2
                    j = rank - i * (i - 1) // 2
                else:
                    i, j = divmod(rank, len(b))
                first, second = a[i], b[j]
                if training and rng.getrandbits(1):
                    first, second = second, first
                pairs.append((first, second, category))
        rng.shuffle(pairs)
        values = torch.tensor(pairs, dtype=torch.long).reshape(-1, 3)
        categories = values[:, 2]
        return ComparisonSample(
            board, values[:, :2], (categories <= PairCategory.HIDDEN_HIDDEN).float(),
            categories, capacities, self.budget,
        )


class SurfaceComparisonDataset(Dataset[ComparisonSample]):
    """Set epoch between fully consumed loader iterations, including persistent workers."""

    def __init__(self, dataset: BoardDataset, *, budget=64, weights=DEFAULT_WEIGHTS, seed=0,
                 extraction_method="hybrid", native=False):
        dataset_type = NativeBoardDataset if native else TorchBoardDataset
        self.boards = dataset_type(dataset, extraction_mode="adaptive", extraction_method=extraction_method,
                                   allow_invalid=native)
        self.sampler = SurfacePairSampler(budget, weights, seed)
        self._epoch = torch.zeros((), dtype=torch.long).share_memory_()

    def set_epoch(self, epoch: int):
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self._epoch.fill_(epoch)

    def __len__(self):
        return len(self.boards)

    def __getitem__(self, index):
        board = self.boards[index]
        if not isinstance(self.boards, NativeBoardDataset):
            return self.sampler.sample(board, self._epoch.item())
        native = collate_native_boards([board])
        cells = single_board_cells(native)
        return replace(self.sampler.sample(cells, self._epoch.item()), native=native)


@dataclass
class SamplingDiagnostics:
    """Board counts reflect returned pairs. Missing counts use raw capacity before weights."""

    boards: int = 0
    with_pairs: int = 0
    without_pairs: int = 0
    requested: int = 0
    actual: int = 0
    positive: int = 0
    negative: int = 0
    short_boards: int = 0
    counts: Counter = field(default_factory=lambda: Counter(dict.fromkeys(PairCategory, 0)))
    missing: Counter = field(default_factory=Counter)
    exhausted: Counter = field(default_factory=Counter)

    def update(self, sample: ComparisonSample):
        self.boards += 1
        self.requested += sample.requested
        actual = len(sample.targets)
        self.with_pairs += actual > 0
        self.without_pairs += actual == 0
        self.actual += actual
        self.short_boards += actual < sample.requested
        positive = int(sample.targets.sum())
        self.positive += positive
        self.negative += actual - positive
        counts = Counter(sample.categories.tolist())
        self.counts.update(counts)
        for category in PairCategory:
            capacity = sample.capacities[category]
            if not capacity:
                self.missing[category] += 1
            elif counts[category] == capacity:
                self.exhausted[category] += 1
