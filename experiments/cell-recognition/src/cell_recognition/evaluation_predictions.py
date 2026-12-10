"""Compact, validated per-cell predictions for standalone evaluations.

Cell arrays are row-major and partitioned by offsets. Confidence is a model
score, not a calibration guarantee. NPZ files never contain pickle objects.
"""

from dataclasses import dataclass

import numpy as np

from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

PREDICTION_VERSION = 1


class PredictionCollector:
    """Collect detached CPU results from the evaluator's existing forward pass."""

    def __init__(self, factorized):
        self.factorized = factorized
        self.boards = []
        self.parts = {key: [] for key in (
            "visible_true", "visible_pred", "extraction_valid", "confidence",
        )}
        if factorized:
            self.parts.update({key: [] for key in (
                "surface_true", "surface_valid", "content_true", "surface_pred", "content_pred", "invalid_mass",
            )})

    def __call__(self, batch, details):
        for metadata in batch.metadata:
            self.boards.append((metadata.split, metadata.sample_id, metadata.board_id, metadata.game_state_id,
                                metadata.rows, metadata.columns))
        values = {
            "visible_true": batch.visible, "visible_pred": details.visible,
            "extraction_valid": batch.extraction_valid, "confidence": details.confidence,
        }
        if self.factorized:
            values.update(surface_true=batch.surface, surface_valid=batch.surface_valid, content_true=batch.content,
                          surface_pred=details.surface, content_pred=details.content, invalid_mass=details.invalid_mass)
        for name, value in values.items():
            dtype = np.bool_ if name.endswith("valid") else np.float32 if name in ("confidence", "invalid_mass") else np.int8
            self.parts[name].append(value.detach().cpu().numpy().astype(dtype, copy=True))

    def arrays(self):
        boards = self.boards
        shape = np.asarray([(row[4], row[5]) for row in boards], dtype=np.int32).reshape(-1, 2)
        offsets = np.concatenate((np.array([0], dtype=np.int64), np.cumsum(shape.prod(axis=1), dtype=np.int64)))
        result = {
            "version": np.array(PREDICTION_VERSION, dtype=np.int16),
            "split": np.asarray([row[0] for row in boards], dtype=np.str_),
            "sample_id": np.asarray([row[1] for row in boards], dtype=np.str_),
            "board_id": np.asarray([row[2] for row in boards], dtype=np.str_),
            "game_state_id": np.asarray([row[3] for row in boards], dtype=np.str_),
            "shape": shape,
            "offsets": offsets,
        }
        result.update({name: np.concatenate(parts) for name, parts in self.parts.items()})
        return result


def order_predictions(arrays, sample_ids):
    """Restore selected-inventory order after resolution-bucketed evaluation."""
    observed = arrays["sample_id"].tolist()
    expected = list(sample_ids)
    if len(set(observed)) != len(observed) or len(expected) != len(observed) or set(expected) != set(observed):
        raise ValueError("Prediction board identities differ from selected inventory")
    if observed == expected:
        return arrays
    indices = {name: i for i, name in enumerate(observed)}
    order = [indices[name] for name in expected]
    offsets = arrays["offsets"]
    result = {"version": arrays["version"]}
    for name in ("split", "sample_id", "board_id", "game_state_id", "shape"):
        result[name] = arrays[name][order]
    result["offsets"] = np.concatenate((offsets[:1], np.cumsum(np.diff(offsets)[order], dtype=np.int64)))
    for name in arrays.keys() - result.keys():
        result[name] = np.concatenate([arrays[name][offsets[i]:offsets[i + 1]] for i in order])
    return result


@dataclass(frozen=True)
class SavedPredictions:
    arrays: dict[str, np.ndarray]

    def board(self, index):
        """Return cell-array views for one board, reshaped to its saved dimensions."""
        a = self.arrays
        start, end = a["offsets"][index:index + 2]
        shape = tuple(a["shape"][index])
        fields = ("visible_true", "visible_pred", "extraction_valid", "confidence", "surface_true",
                  "surface_valid", "content_true", "surface_pred", "content_pred", "invalid_mass")
        return {name: a[name][start:end].reshape(shape) for name in fields if name in a}


def validate_predictions(arrays, *, split, sample_ids, factorized, report):
    """Validate compact arrays and cross-check the aggregate and board counts."""
    required = {"version", "split", "sample_id", "board_id", "game_state_id", "shape", "offsets",
                "visible_true", "visible_pred", "extraction_valid", "confidence"}
    factor = {"surface_true", "surface_valid", "content_true", "surface_pred", "content_pred", "invalid_mass"}
    if set(arrays) != required | (factor if factorized else set()):
        raise ValueError("Prediction fields do not match architecture")
    a = arrays
    if a["version"].shape != () or a["version"].dtype != np.int16 or int(a["version"]) != PREDICTION_VERSION:
        raise ValueError("Unsupported prediction version")
    count = len(sample_ids)
    for key in ("split", "sample_id", "board_id", "game_state_id"):
        if a[key].shape != (count,) or a[key].dtype.kind != "U" or any(not value for value in a[key]):
            raise ValueError(f"Invalid board identity array: {key}")
    if (a["split"].tolist() != [split] * count or a["sample_id"].tolist() != list(sample_ids)
            or len(set(a["sample_id"].tolist())) != count):
        raise ValueError("Prediction split or sample identities differ from evaluated inventory")
    shape, offsets = a["shape"], a["offsets"]
    if (shape.dtype != np.int32 or shape.shape != (count, 2) or np.any(shape <= 0)
            or offsets.dtype != np.int64 or offsets.shape != (count + 1,) or offsets[0] != 0
            or not np.array_equal(np.diff(offsets), shape.astype(np.int64).prod(axis=1))):
        raise ValueError("Invalid board dimensions or offsets")
    total = int(offsets[-1])
    for key in required | (factor if factorized else set()):
        if key in ("version", "split", "sample_id", "board_id", "game_state_id", "shape", "offsets"):
            continue
        dtype = np.bool_ if key.endswith("valid") else np.float32 if key in ("confidence", "invalid_mass") else np.int8
        if a[key].shape != (total,) or a[key].dtype != dtype:
            raise ValueError(f"Invalid prediction array shape or dtype: {key}")
    for key, classes in (("visible_true", VISIBLE_CLASSES), ("visible_pred", VISIBLE_CLASSES)):
        if np.any((a[key] < 0) | (a[key] >= len(classes))):
            raise ValueError(f"Invalid class IDs: {key}")
    for key in ("confidence", "invalid_mass") if factorized else ("confidence",):
        if not np.isfinite(a[key]).all() or np.any((a[key] < 0) | (a[key] > 1)):
            raise ValueError(f"Invalid probability: {key}")
    if factorized:
        for key, classes in (("content_true", CONTENT_CLASSES), ("content_pred", CONTENT_CLASSES),
                             ("surface_pred", SURFACE_CLASSES)):
            if np.any((a[key] < 0) | (a[key] >= len(classes))):
                raise ValueError(f"Invalid class IDs: {key}")
        s, valid = a["surface_true"], a["surface_valid"]
        if np.any((s[valid] < 0) | (s[valid] >= len(SURFACE_CLASSES))) or np.any(s[~valid] != -1):
            raise ValueError("Invalid or ignored surface targets")
    valid = a["extraction_valid"]
    correct = valid & (a["visible_true"] == a["visible_pred"])
    confusion = np.zeros((len(VISIBLE_CLASSES), len(VISIBLE_CLASSES)), dtype=np.int64)
    np.add.at(confusion, (a["visible_true"][valid], a["visible_pred"][valid]), 1)
    bm = report["board_metrics"]
    if (report["num_boards"] != count or bm["boards"] != count or bm["cell_slots"] != total
            or bm["supervised_cells"] != int(valid.sum()) or bm["correct_cells"] != int(correct.sum())
            or report["supervised_cells"] != int(valid.sum())
            or report["classification"]["confusion"] != confusion.tolist()):
        raise ValueError("Prediction counts differ from saved report")
    complete = exact = 0
    records = report["board_results"]
    if len(records) != count:
        raise ValueError("Prediction boards differ from saved report")
    for i, record in enumerate(records):
        start, end = offsets[i:i + 2]
        if (record["split"] != split or record["sample_id"] != a["sample_id"][i]
                or record["board_id"] != a["board_id"][i] or record["game_state_id"] != a["game_state_id"][i]
                or record["shape"] != shape[i].tolist() or record["supervised_cells"] != int(valid[start:end].sum())
                or record["correct_cells"] != int(correct[start:end].sum())):
            raise ValueError("Prediction board differs from saved report")
        complete += bool(valid[start:end].all())
        exact += bool(correct[start:end].all())
    if bm["complete_boards"] != complete or bm["exact_boards"] != exact:
        raise ValueError("Prediction board completeness differs from saved report")
    if factorized:
        surface_mask = valid & a["surface_valid"]
        surface_confusion = np.zeros((len(SURFACE_CLASSES), len(SURFACE_CLASSES)), dtype=np.int64)
        content_confusion = np.zeros((len(CONTENT_CLASSES), len(CONTENT_CLASSES)), dtype=np.int64)
        np.add.at(surface_confusion, (a["surface_true"][surface_mask], a["surface_pred"][surface_mask]), 1)
        np.add.at(content_confusion, (a["content_true"][valid], a["content_pred"][valid]), 1)
        dual = report["dual"]
        if (dual["surface_count"] != int(surface_mask.sum()) or dual["content_count"] != int(valid.sum())
                or dual["surface_confusion"] != surface_confusion.tolist()
                or dual["content_confusion"] != content_confusion.tolist()):
            raise ValueError("Factorized prediction counts differ from saved report")
    return SavedPredictions(a)


def load_predictions(path, *, split, sample_ids, factorized, report):
    with np.load(path, allow_pickle=False) as saved:
        arrays = {key: saved[key] for key in saved.files}
    return validate_predictions(arrays, split=split, sample_ids=sample_ids, factorized=factorized, report=report)
