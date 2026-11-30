"""Compact, identity-checked visible prediction comparisons.

This module does not perform inference. Predictions must come from the shared
evaluation dispatcher, with one record per complete board.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .labels import SURFACE_CLASSES, VISIBLE_CLASSES
from .metrics import ClassificationMetrics, _BoardTotals, _classification_metrics
from .dataset.schema import label_contract
from .checkpoints import REFERENCE_EXTRACTOR


@dataclass(frozen=True)
class SurfaceAmbiguity:
    hidden_support: int
    empty_support: int
    hidden_recall: float | None
    empty_recall: float | None
    hidden_as_empty: float | None
    empty_as_hidden: float | None
    restricted_accuracy: float | None


def surface_ambiguity(metrics: ClassificationMetrics) -> SurfaceAmbiguity:
    """Summarize canonical predictions on hidden and revealed-empty targets."""
    hidden = VISIBLE_CLASSES.index("hidden")
    empty = VISIBLE_CLASSES.index("revealed_empty")
    h, e = metrics.per_class[hidden], metrics.per_class[empty]
    support = h.support + e.support
    correct = metrics.confusion[hidden][hidden] + metrics.confusion[empty][empty]
    return SurfaceAmbiguity(
        h.support, e.support, h.recall if h.support else None, e.recall if e.support else None,
        metrics.hidden_as_empty.rate, metrics.empty_as_hidden.rate,
        correct / support if support else None,
    )


def strong_palette_categories(provenance: dict) -> tuple[str | None, str | None]:
    """Return saved accepted palette categories, or unavailable for older data."""
    palette = provenance.get("strong_palette")
    if palette is None:
        return None, None
    return palette.get("realized_relationship"), palette.get("digit_mode")


def surface_presence(surface, surface_valid, extraction_valid) -> str:
    """Classify observed supervised surfaces; unknown slots do not vote.

    A partially unknown board is classified by its known valid cells. No usable
    surface labels yields ``unknown``. A single observed surface therefore does
    not establish that an unknown cell has that same surface.
    """
    usable = np.asarray(surface_valid, dtype=bool) & np.asarray(extraction_valid, dtype=bool)
    values = np.asarray(surface)[usable]
    if np.any((values < 0) | (values >= len(SURFACE_CLASSES))):
        raise ValueError("Invalid supervised surface target")
    seen = set(values.tolist())
    if seen == {0, 1}:
        return "both"
    if seen == {0}:
        return "unrevealed_only"
    if seen == {1}:
        return "revealed_only"
    return "unknown"


def check_compatibility(checkpoints: dict[str, dict], architectures: dict[str, str],
                        manifest: dict, evaluation_identity: dict) -> dict:
    """Validate evaluation contracts and describe controlled-run differences.

    Checkpoints must already have been validated by ``read_checkpoint``. The
    selected dataset uses the production train/validation identity; that
    inventory is not a content hash and does not cover test files.
    """
    if not checkpoints:
        raise ValueError("Select at least one model")
    if manifest.get("labels") != label_contract():
        raise ValueError("Evaluation label taxonomy differs from the canonical contract")
    for field in ("dataset_name", "schema_version", "config_sha256", "evaluation_policy", "provenance"):
        if field not in manifest or evaluation_identity.get(field) != manifest[field]:
            raise ValueError(f"Evaluation dataset identity differs: {field}")
    first = next(iter(checkpoints.values()))
    fields = ("optimizer", "learning_rate", "weight_decay", "scheduler", "cosine_t_max", "cosine_eta_min", "precision", "seed", "cell_budget",
              "train_shuffle", "validation_shuffle", "train_split", "validation_split", "epochs", "patience", "device", "workers")
    differences = {}
    for name, state in checkpoints.items():
        if name not in architectures or state.get("architecture") != architectures[name]:
            raise ValueError(f"Requested architecture does not match {name}")
        if state.get("labels") != manifest["labels"]:
            raise ValueError(f"Label taxonomy differs for {name}")
        if state.get("preprocessing") != first.get("preprocessing"):
            raise ValueError(f"Preprocessing differs for {name}")
        dataset = state.get("dataset")
        if (not isinstance(dataset, dict) or not {"config_sha256", "manifest_sha256", "inventory_sha256",
                "schema_version", "dataset_name", "evaluation_policy", "provenance", "split_counts"} <= dataset.keys()
                or dataset.get("config_sha256") != manifest.get("config_sha256")):
            raise ValueError(f"Dataset sampling fingerprint differs for {name}")
        if dataset.get("schema_version") != manifest.get("schema_version"):
            raise ValueError(f"Dataset schema differs for {name}")
        if dataset.get("evaluation_policy") != manifest.get("evaluation_policy"):
            raise ValueError(f"Dataset evaluation policy differs for {name}")
        config = state.get("training_config", state["config"])
        baseline_config = first.get("training_config", first["config"])
        defaults = {"scheduler": "none", "cosine_t_max": 50, "cosine_eta_min": 1e-5}
        changed = [field for field in fields
                   if config.get(field, defaults.get(field)) != baseline_config.get(field, defaults.get(field))]
        if state.get("extraction_implementation", REFERENCE_EXTRACTOR) != first.get("extraction_implementation", REFERENCE_EXTRACTOR):
            changed.append("extraction_implementation")
        if state["dataset"] != first["dataset"]:
            changed.append("training_dataset_identity")
        if state.get("completed_epochs", state["epoch"]) != first.get("completed_epochs", first["epoch"]):
            changed.append("completed_epochs")
        if state.get("resolved_device") != first.get("resolved_device"):
            changed.append("resolved_device")
        if changed:
            differences[name] = changed
    return {"controlled": not differences, "differences": differences,
            "evaluation_matches_training": {
                name: state["dataset"] == evaluation_identity for name, state in checkpoints.items()
            }}


class ComparisonCollector:
    """Collect CPU class IDs and analysis-only strata during streaming evaluation."""

    def __init__(self):
        self.boards = []
        self._groups = {}
        self._surface_support = {}

    def __call__(self, batch, predictions):
        pred = predictions.numpy()
        for index, metadata in enumerate(batch.metadata):
            sl = batch.board_slice(index)
            valid = batch.extraction_valid[sl].numpy().copy()
            targets = batch.visible[sl].numpy().astype(np.int8, copy=True)
            guesses = pred[sl].astype(np.int8, copy=True)
            record = BoardPredictions(
                metadata.split, metadata.sample_id, metadata.board_id, metadata.game_state_id,
                (metadata.rows, metadata.columns), batch.row_indices[sl].numpy().astype(np.int16, copy=True),
                batch.column_indices[sl].numpy().astype(np.int16, copy=True), targets, valid, guesses,
            )
            self.boards.append(record)
            relationship, digit = strong_palette_categories(metadata.provenance)
            presence = surface_presence(batch.surface[sl].numpy(), batch.surface_valid[sl].numpy(), valid)
            categories = {"surface_presence": presence,
                          "palette_relationship": relationship or "unavailable",
                          "digit_mode": digit or "unavailable"}
            for dimension, category in categories.items():
                key = dimension, category
                if key not in self._groups:
                    self._groups[key] = (_BoardTotals(), np.zeros((len(VISIBLE_CLASSES), len(VISIBLE_CLASSES)), dtype=np.int64))
                totals, confusion = self._groups[key]
                actual, predicted = targets[valid], guesses[valid]
                totals.add(len(valid), int(valid.sum()), int(np.count_nonzero(actual == predicted)))
                np.add.at(confusion, (actual, predicted), 1)
                known = int(np.count_nonzero(valid & batch.surface_valid[sl].numpy()))
                previous_known, previous_unknown = self._surface_support.get(key, (0, 0))
                self._surface_support[key] = (previous_known + known, previous_unknown + int(valid.sum()) - known)

    def strata(self):
        return {key: (totals.summarize(), _classification_metrics(confusion))
                for key, (totals, confusion) in self._groups.items()}

    def surface_support(self):
        """Return known and unknown surface-label counts among valid cells."""
        return dict(self._surface_support)


@dataclass(frozen=True)
class BoardPredictions:
    split: str
    sample_id: str
    board_id: str
    game_state_id: str
    shape: tuple[int, int]
    rows: NDArray
    columns: NDArray
    targets: NDArray
    valid: NDArray
    predictions: NDArray

    @property
    def key(self) -> tuple[str, str]:
        return self.split, self.sample_id


@dataclass(frozen=True)
class PairedBoard:
    key: tuple[str, str]
    supervised: int
    earlier_correct: int
    later_correct: int
    difference: float | None


@dataclass(frozen=True)
class PairedComparison:
    boards: tuple[PairedBoard, ...]
    both_correct: int
    corrected: int
    regressed: int
    both_incorrect: int
    excluded_boards: int
    mean_difference: float | None
    median_difference: float | None
    improved_boards: int
    unchanged_boards: int
    regressed_boards: int


def _index(records: list[BoardPredictions]) -> dict[tuple[str, str], BoardPredictions]:
    indexed = {}
    for record in records:
        if record.key in indexed:
            raise ValueError(f"Duplicate board identity: {record.key}")
        if (len(record.shape) != 2 or any(type(x) is not int or x <= 0 for x in record.shape)):
            raise ValueError(f"Invalid board shape: {record.key}")
        count = record.shape[0] * record.shape[1]
        arrays = (record.rows, record.columns, record.targets, record.valid, record.predictions)
        if any(not isinstance(x, np.ndarray) or x.shape != (count,) for x in arrays):
            raise ValueError(f"Invalid cell arrays: {record.key}")
        if record.valid.dtype != np.bool_:
            raise ValueError(f"Invalid extraction mask: {record.key}")
        for x in (record.rows, record.columns, record.targets, record.predictions):
            if not np.issubdtype(x.dtype, np.integer):
                raise ValueError(f"Expected integer cell data: {record.key}")
        positions = np.arange(count)
        if (not np.array_equal(record.rows, positions // record.shape[1])
                or not np.array_equal(record.columns, positions % record.shape[1])):
            raise ValueError(f"Invalid cell coordinates: {record.key}")
        for values in (record.targets, record.predictions):
            selected = values[record.valid]
            if np.any((selected < 0) | (selected >= len(VISIBLE_CLASSES))):
                raise ValueError(f"Invalid canonical visible class: {record.key}")
        indexed[record.key] = record
    return indexed


def compare_predictions(earlier: list[BoardPredictions], later: list[BoardPredictions]) -> PairedComparison:
    """Pair by split/sample ID, rejecting any differing observations or masks.

    Differences are fractions, not percentages. Ties use integer correct-cell
    counts; boards without supervised cells are excluded from board statistics.
    """
    first, second = _index(earlier), _index(later)
    if first.keys() != second.keys():
        raise ValueError("Compared board identities differ")
    boards = []
    both = corrected = regressed = neither = 0
    for key in sorted(first):
        a, b = first[key], second[key]
        if (a.board_id, a.game_state_id, a.shape) != (b.board_id, b.game_state_id, b.shape):
            raise ValueError(f"Board metadata differs: {key}")
        for name in ("rows", "columns", "targets", "valid"):
            if not np.array_equal(getattr(a, name), getattr(b, name)):
                raise ValueError(f"Board {name} differs: {key}")
        valid = a.valid
        ac = a.predictions[valid] == a.targets[valid]
        bc = b.predictions[valid] == b.targets[valid]
        both += int(np.count_nonzero(ac & bc))
        corrected += int(np.count_nonzero(~ac & bc))
        regressed += int(np.count_nonzero(ac & ~bc))
        neither += int(np.count_nonzero(~ac & ~bc))
        count, ca, cb = int(valid.sum()), int(ac.sum()), int(bc.sum())
        boards.append(PairedBoard(key, count, ca, cb, (cb - ca) / count if count else None))
    supervised = sum(board.supervised for board in boards)
    if both + corrected + regressed + neither != supervised:
        raise AssertionError("Cell transition counts do not conserve supervision")
    if corrected - regressed != sum(b.later_correct - b.earlier_correct for b in boards):
        raise AssertionError("Cell transitions disagree with board correct counts")
    eligible = [board for board in boards if board.difference is not None]
    differences = [board.difference for board in eligible]
    return PairedComparison(
        tuple(boards), both, corrected, regressed, neither, len(boards) - len(eligible),
        float(np.mean(differences)) if differences else None,
        float(np.median(differences)) if differences else None,
        sum(b.later_correct > b.earlier_correct for b in eligible),
        sum(b.later_correct == b.earlier_correct for b in eligible),
        sum(b.later_correct < b.earlier_correct for b in eligible),
    )
