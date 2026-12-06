"""Deterministic selections from saved evaluation predictions and metadata."""

from dataclasses import dataclass
from random import Random

import numpy as np

from .dataset import BoardDataset
from .dataset.schema import source_pitch
from .labels import VISIBLE_CLASSES
from .evaluation_reporting import board_summary, metadata_categories


@dataclass(frozen=True)
class CellExample:
    board_index: int
    split: str
    sample_id: str
    board_id: str
    row: int
    column: int
    true_class: str
    predicted_class: str
    confidence: float


@dataclass(frozen=True)
class CellSelection:
    support: int
    total: int
    affected_boards: int
    rate: float | None
    examples: tuple[CellExample, ...]
    ranking: str = "Confidence descending; one example per board first, then remaining examples in confidence order."


def _limit(value):
    if type(value) is not int or value < 0:
        raise ValueError("limit must be a nonnegative integer")


def _class_id(name):
    if name not in VISIBLE_CLASSES:
        raise ValueError(f"Unknown visible class: {name!r}")
    return VISIBLE_CLASSES.index(name)


def evaluated_metadata(result, split, dataset_root=None):
    """Load annotations for saved sample IDs only, without decoding RGB boards."""
    if split not in result.predictions:
        raise ValueError(f"Unavailable evaluation split: {split}")
    root = dataset_root if dataset_root is not None else result.provenance["evaluation_dataset_root"]
    source = BoardDataset(root, split)
    indices = {name: index for index, name in enumerate(source.sample_ids)}
    arrays = result.predictions[split].arrays
    metadata = []
    for index, sample_id in enumerate(arrays["sample_id"]):
        if str(sample_id) not in indices:
            raise ValueError("Evaluated sample is missing from dataset")
        board = source.load_metadata(indices[str(sample_id)])
        if (board.board_id != arrays["board_id"][index] or board.game_state_id != arrays["game_state_id"][index]
                or [board.rows, board.columns] != arrays["shape"][index].tolist()):
            raise ValueError("Dataset board identity differs from evaluation")
        cells = result.predictions[split].board(index)
        targets = {"visible_true": board.visible}
        if "surface_true" in cells:
            targets.update(surface_true=board.surface, surface_valid=board.surface_valid, content_true=board.content)
        if any(not np.array_equal(cells[name], value) for name, value in targets.items()):
            raise ValueError("Dataset targets differ from evaluation")
        metadata.append(board)
    return source, tuple(metadata)


def _examples(predictions, mask, limit):
    _limit(limit)
    a = predictions.arrays
    found = []
    affected = 0
    for board_index in range(len(a["sample_id"])):
        start, end = a["offsets"][board_index:board_index + 2]
        if np.any(mask[start:end]):
            affected += 1
        if limit == 0:
            continue
        columns = int(a["shape"][board_index, 1])
        for position in np.flatnonzero(mask[start:end]):
            flat = int(start + position)
            found.append(CellExample(
                board_index, str(a["split"][board_index]), str(a["sample_id"][board_index]),
                str(a["board_id"][board_index]), int(position // columns), int(position % columns),
                VISIBLE_CLASSES[int(a["visible_true"][flat])], VISIBLE_CLASSES[int(a["visible_pred"][flat])],
                float(a["confidence"][flat]),
            ))
    found.sort(key=lambda x: (-x.confidence, x.split, x.sample_id, x.board_id, x.row, x.column))
    unique, remaining, seen = [], [], set()
    for example in found:
        key = (example.split, example.sample_id)
        if key not in seen:
            unique.append(example)
            seen.add(key)
        else:
            remaining.append(example)
    return tuple((unique + remaining)[:limit]), affected


def false_negatives(predictions, class_name, *, limit=10):
    class_id = _class_id(class_name)
    a = predictions.arrays
    eligible = a["extraction_valid"] & (a["visible_true"] == class_id)
    failures = eligible & (a["visible_pred"] != class_id)
    support, total = int(eligible.sum()), int(failures.sum())
    examples, boards = _examples(predictions, failures, limit)
    return CellSelection(support, total, boards, total / support if support else None, examples)


def false_positives(predictions, class_name, *, limit=10):
    class_id = _class_id(class_name)
    a = predictions.arrays
    eligible = a["extraction_valid"] & (a["visible_pred"] == class_id)
    failures = eligible & (a["visible_true"] != class_id)
    support, total = int(eligible.sum()), int(failures.sum())
    examples, boards = _examples(predictions, failures, limit)
    return CellSelection(support, total, boards, (support - total) / support if support else None, examples)


def confusion_pairs(predictions, *, rank="count"):
    if rank not in ("count", "rate"):
        raise ValueError("rank must be count or rate")
    a = predictions.arrays
    valid = a["extraction_valid"]
    rows = []
    for true_id, true_name in enumerate(VISIBLE_CLASSES):
        support = int((valid & (a["visible_true"] == true_id)).sum())
        for pred_id, pred_name in enumerate(VISIBLE_CLASSES):
            if true_id == pred_id:
                continue
            mask = valid & (a["visible_true"] == true_id) & (a["visible_pred"] == pred_id)
            count = int(mask.sum())
            if count:
                _, boards = _examples(predictions, mask, 0)
                rows.append({"true_class": true_name, "predicted_class": pred_name, "count": count,
                             "support": support, "rate": count / support, "affected_boards": boards})
    key = (lambda row: (-row["count"], -row["rate"], row["true_class"], row["predicted_class"])) if rank == "count" else (
        lambda row: (-row["rate"], -row["count"], row["true_class"], row["predicted_class"]))
    return sorted(rows, key=key)


def confusion_examples(predictions, true_class, predicted_class, *, limit=10):
    true_id, pred_id = _class_id(true_class), _class_id(predicted_class)
    if true_id == pred_id:
        raise ValueError("Confusion pairs must have different classes")
    a = predictions.arrays
    eligible = a["extraction_valid"] & (a["visible_true"] == true_id)
    mask = eligible & (a["visible_pred"] == pred_id)
    support, total = int(eligible.sum()), int(mask.sum())
    examples, boards = _examples(predictions, mask, limit)
    return CellSelection(support, total, boards, total / support if support else None, examples)


def worst_boards(report, category, *, limit=10):
    """Rank distinct recognition or extraction categories using saved board counts."""
    _limit(limit)
    if category not in ("accuracy", "errors", "incomplete"):
        raise ValueError("category must be accuracy, errors or incomplete")
    boards = board_summary(report)["boards"]
    if category == "accuracy":
        boards = [row for row in boards if row["accuracy"] is not None]
        key = lambda row: (row["accuracy"], row["split"], row["sample_id"])
    elif category == "errors":
        boards = [row for row in boards if row["valid_cells"] > 0]
        key = lambda row: (-row["errors"], row["split"], row["sample_id"])
    else:
        boards = [row for row in boards if row["invalid_slots"] > 0]
        key = lambda row: (-row["invalid_slots"], row["split"], row["sample_id"])
    boards.sort(key=key)
    return {"total": len(boards), "examples": boards[:limit]}


def representative_boards(predictions, metadata, *, random_examples=5, seed=42):
    """Select only evaluated boards, with combined reasons and unavailable categories."""
    _limit(random_examples)
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    a = predictions.arrays
    if len(metadata) != len(a["sample_id"]):
        raise ValueError("Metadata and evaluated boards differ")
    for i, board in enumerate(metadata):
        if (board.split != a["split"][i] or board.sample_id != a["sample_id"][i]
                or board.board_id != a["board_id"][i] or board.game_state_id != a["game_state_id"][i]):
            raise ValueError("Metadata and evaluated board identities differ")
    chosen, unavailable = {}, []

    def choose(index, reason):
        chosen.setdefault(index, []).append(reason)

    count = len(metadata)
    for index in Random(seed).sample(range(count), min(random_examples, count)):
        choose(index, "random")
    if not count:
        return {"examples": [], "unavailable": ["no evaluated boards"]}
    for style in sorted({board.rendering["style"] for board in metadata}):
        choose(next(i for i, board in enumerate(metadata) if board.rendering["style"] == style), f"style: {style}")
    pitch = [min(source_pitch(board.annotation["source"])) for board in metadata]
    size = [board.rows * board.columns for board in metadata]
    for values, label in ((pitch, "actual pitch"), (size, "board size")):
        choose(min(range(count), key=lambda i: (values[i], str(a["sample_id"][i]))), f"smallest {label}")
        choose(min(range(count), key=lambda i: (-values[i], str(a["sample_id"][i]))), f"largest {label}")
    for field, value in (("appearance", "default"), ("appearance", "mixed"),
                         ("color_mode", "light"), ("color_mode", "dark")):
        matches = []
        for i, board in enumerate(metadata):
            if field == "appearance":
                observed = (board.provenance["sampling"]["games"][0]["appearance"]["appearance_mode"]
                            if board.annotation["schema_version"] == 3 else None)
            else:
                observed = metadata_categories(board)[field]
            if observed == value:
                matches.append(i)
        reason = f"{field}: {value}"
        if matches:
            choose(matches[0], reason)
        else:
            unavailable.append(reason)
    return {"examples": [{"board_index": i, "split": str(a["split"][i]), "sample_id": str(a["sample_id"][i]),
                          "reasons": reasons} for i, reasons in chosen.items()], "unavailable": unavailable}
