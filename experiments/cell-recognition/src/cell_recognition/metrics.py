"""Streaming classification, board, and independent-stratum metrics."""

from collections import defaultdict
from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from .dataset.schema import SCHEMA_VERSION
from .data import PackedBoardBatch
from .dataset.statistics import _progress_bin
from .dataset.loader import BoardMetadata
from .labels import VISIBLE_CLASSES

_CLASS_COUNT = len(VISIBLE_CLASSES)
_NUMBERED_IDS = tuple(VISIBLE_CLASSES.index(name) for name in VISIBLE_CLASSES[1:9])
_ACTUAL_PITCH_RANGES = (
    (8, "<8 px"), (12, "[8, 12) px"), (20, "[12, 20) px"),
    (32, "[20, 32) px"), (48, "[32, 48) px"), (math.inf, "≥48 px"),
)


def _ratio(numerator: int | float, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


@dataclass(frozen=True)
class ClassMetrics:
    name: str
    support: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class DirectionalError:
    count: int
    support: int

    @property
    def rate(self) -> float | None:
        return _ratio(self.count, self.support)


@dataclass(frozen=True)
class ClassificationMetrics:
    """Confusion rows are true classes and columns predicted, in canonical order.

    Per-class zero denominators give 0. Macros include all ground-truth-
    supported classes, including those never predicted. A missing denominator
    for overall accuracy, a macro, or a directional error rate gives None.
    """

    confusion: tuple[tuple[int, ...], ...]
    per_class: tuple[ClassMetrics, ...]
    accuracy: float | None
    supported_classes: int
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    hidden_as_empty: DirectionalError
    empty_as_hidden: DirectionalError


def _classification_metrics(confusion: np.ndarray) -> ClassificationMetrics:
    support = confusion.sum(axis=1).tolist()
    predicted = confusion.sum(axis=0).tolist()
    diagonal = confusion.diagonal().tolist()
    per_class = tuple(
        ClassMetrics(name, actual, _ratio(correct, guesses) or 0.0,
                     _ratio(correct, actual) or 0.0, _ratio(2 * correct, actual + guesses) or 0.0)
        for name, actual, guesses, correct in zip(VISIBLE_CLASSES, support, predicted, diagonal, strict=True)
    )
    supported = [row for row in per_class if row.support]
    hidden = VISIBLE_CLASSES.index("hidden")
    empty = VISIBLE_CLASSES.index("revealed_empty")
    return ClassificationMetrics(
        confusion=tuple(map(tuple, confusion.tolist())),
        per_class=per_class,
        accuracy=_ratio(sum(diagonal), sum(support)),
        supported_classes=len(supported),
        macro_precision=_ratio(sum(row.precision for row in supported), len(supported)),
        macro_recall=_ratio(sum(row.recall for row in supported), len(supported)),
        macro_f1=_ratio(sum(row.f1 for row in supported), len(supported)),
        hidden_as_empty=DirectionalError(int(confusion[hidden, empty]), support[hidden]),
        empty_as_hidden=DirectionalError(int(confusion[empty, hidden]), support[empty]),
    )


@dataclass(frozen=True)
class BoardResult:
    split: str
    sample_id: str
    board_id: str
    game_state_id: str
    shape: tuple[int, int]
    supervised_cells: int
    correct_cells: int

    @property
    def cell_accuracy(self) -> float | None:
        return _ratio(self.correct_cells, self.supervised_cells)


@dataclass(frozen=True)
class BoardMetrics:
    """Mean board accuracy uses boards with supervision. Exact uses complete boards.

    Incomplete boards contribute their valid cells to cell accuracy. Zero valid
    cells exclude a board from mean board accuracy. Any missing cells exclude
    it from the exact-board denominator, regardless of its predictions.
    """

    boards: int
    cell_slots: int
    supervised_cells: int
    correct_cells: int
    boards_with_supervision: int
    complete_boards: int
    exact_boards: int
    mean_board_accuracy: float | None

    @property
    def cell_accuracy(self) -> float | None:
        return _ratio(self.correct_cells, self.supervised_cells)

    @property
    def exact_board_accuracy(self) -> float | None:
        return _ratio(self.exact_boards, self.complete_boards)

    @property
    def incomplete_boards(self) -> int:
        return self.boards - self.complete_boards


class _BoardTotals:
    def __init__(self) -> None:
        self.boards = self.slots = self.supervised = self.correct = 0
        self.with_supervision = self.complete = self.exact = 0
        self.accuracy_sum = 0.0

    def add(self, slots: int, supervised: int, correct: int) -> None:
        self.boards += 1
        self.slots += slots
        self.supervised += supervised
        self.correct += correct
        self.complete += supervised == slots
        self.exact += correct == slots
        if supervised:
            self.with_supervision += 1
            self.accuracy_sum += correct / supervised

    def summarize(self) -> BoardMetrics:
        return BoardMetrics(
            self.boards, self.slots, self.supervised, self.correct, self.with_supervision,
            self.complete, self.exact, _ratio(self.accuracy_sum, self.with_supervision),
        )


def _strata(metadata: BoardMetadata) -> dict[str, str]:
    numbered = int(np.count_nonzero(np.isin(metadata.visible, _NUMBERED_IDS)))
    version = metadata.annotation["schema_version"]
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported dataset schema version: {version!r}")
    sampling = metadata.provenance["sampling"]["games"][0]
    appearance = sampling["appearance"]["appearance_mode"]
    if appearance not in ("default", "mixed"):
        raise ValueError("Invalid schema 5 appearance mode")
    pitch = metadata.provenance["final_pitch"]
    if (not isinstance(pitch, (list, tuple)) or len(pitch) != 2
            or any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                   for value in pitch)):
        raise ValueError("Invalid schema 5 final pitch")
    actual = min(pitch)
    appearance_and_pitch = {
        "appearance_mode": appearance,
        "actual_pitch_range_px": next(name for upper, name in _ACTUAL_PITCH_RANGES if actual < upper),
    }
    strata = {
        "style": metadata.rendering["style"],
        **appearance_and_pitch,
        "generation_mode": metadata.provenance.get("generation_mode", "unavailable"),
        "numbered_proportion": _progress_bin(numbered / metadata.visible.size),
        "numbered_presence": "has_numbered_cells" if numbered else "no_numbered_cells",
    }
    status = metadata.annotation["source"]["status"]
    if status is not None:
        strata["status"] = status
    if any(not isinstance(value, str) for value in strata.values()):
        raise ValueError("Metric strata must have string values")
    return strata


class VisibleMetricsAccumulator:
    """Accumulate CPU class IDs and retain only counts and optional board records."""

    def __init__(self, *, record_boards: bool = False) -> None:
        self._confusion = np.zeros((_CLASS_COUNT, _CLASS_COUNT), dtype=np.int64)
        self._boards = _BoardTotals()
        self._records: list[BoardResult] = []
        self._strata: dict[str, dict[str, _BoardTotals]] = defaultdict(lambda: defaultdict(_BoardTotals))
        self._record_boards = record_boards

    def update(self, batch: PackedBoardBatch, predictions: Tensor) -> None:
        if (predictions.device.type != "cpu" or predictions.dtype != torch.int64
                or predictions.shape != (batch.num_cells,)):
            raise ValueError("Expected one CPU int64 prediction per packed cell slot")
        valid = batch.extraction_valid.numpy()
        targets = batch.visible.numpy()
        predicted = predictions.numpy()
        actual, guesses = targets[valid], predicted[valid]
        if ((actual < 0) | (actual >= _CLASS_COUNT) | (guesses < 0) | (guesses >= _CLASS_COUNT)).any():
            raise ValueError("Supervised targets and predictions must be canonical visible class IDs")
        pairs = actual * _CLASS_COUNT + guesses
        self._confusion += np.bincount(pairs, minlength=_CLASS_COUNT**2).reshape(self._confusion.shape)

        correct = valid & (targets == predicted)
        offsets = batch.board_offsets.tolist()
        for index, metadata in enumerate(batch.metadata):
            start, stop = offsets[index:index + 2]
            supervised = int(np.count_nonzero(valid[start:stop]))
            matched = int(np.count_nonzero(correct[start:stop]))
            self._boards.add(stop - start, supervised, matched)
            if self._record_boards:
                self._records.append(BoardResult(
                    metadata.split, metadata.sample_id, metadata.board_id, metadata.game_state_id,
                    (metadata.rows, metadata.columns), supervised, matched,
                ))
                height, width = batch.images.shape[-2:]
                for name, value in (_strata(metadata) | {"extraction_size": f"{height}×{width}"}).items():
                    self._strata[name][value].add(stop - start, supervised, matched)

    def classification(self) -> ClassificationMetrics:
        return _classification_metrics(self._confusion)

    def board_metrics(self) -> BoardMetrics:
        return self._boards.summarize()

    def board_results(self) -> tuple[BoardResult, ...]:
        return tuple(self._records)

    def stratified(self) -> dict[str, dict[str, BoardMetrics]]:
        return {name: {key: totals.summarize() for key, totals in groups.items()}
                for name, groups in self._strata.items()}
