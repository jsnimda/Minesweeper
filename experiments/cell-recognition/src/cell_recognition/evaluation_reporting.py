"""Numerical summaries of saved evaluation reports, without model inference."""

from collections import defaultdict
from dataclasses import asdict
from statistics import median

import numpy as np

from .dataset.schema import SCHEMA_VERSION
from .labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from .metrics import _BoardTotals


def aggregate_table(result):
    """Return one row per requested split; missing splits have available=False."""
    rows = []
    for split in ("val", "test"):
        report = result.reports.get(split)
        if report is None:
            rows.append({"split": split, "available": False})
            continue
        board, classification = report["board_metrics"], report["classification"]
        dual = report.get("dual")
        row = {
            "split": split,
            "available": True,
            "boards": report["num_boards"],
            "cell_slots": board["cell_slots"],
            "valid_cells": board["supervised_cells"],
            "invalid_slots": board["cell_slots"] - board["supervised_cells"],
            "visible_accuracy": classification["accuracy"],
            "visible_nll": report["visible_nll"],
            "supported_classes": classification["supported_classes"],
            "macro_precision": classification["macro_precision"],
            "macro_recall": classification["macro_recall"],
            "macro_f1": classification["macro_f1"],
            "hidden_as_empty_count": classification["hidden_as_empty"]["count"],
            "hidden_as_empty_rate": classification["hidden_as_empty"]["rate"],
            "empty_as_hidden_count": classification["empty_as_hidden"]["count"],
            "empty_as_hidden_rate": classification["empty_as_hidden"]["rate"],
            "objective": report["mean_loss"],
            "surface_loss": dual["surface_loss"] if dual else None,
            "surface_accuracy": dual["surface_accuracy"] if dual else None,
            "surface_count": dual["surface_count"] if dual else None,
            "content_loss": dual["content_loss"] if dual else None,
            "content_accuracy": dual["content_accuracy"] if dual else None,
            "content_count": dual["content_count"] if dual else None,
            "invalid_mass": dual["mean_invalid_mass"] if dual else None,
            "incompatible_argmax_fraction": dual["incompatible_argmax_fraction"] if dual else None,
        }
        rows.append(row)
    return rows


def classification_table(result):
    """Return canonical classes with val/test metrics, including absent splits."""
    rows = []
    for index, name in enumerate(VISIBLE_CLASSES):
        row = {"class": name}
        for split in ("val", "test"):
            report = result.reports.get(split)
            if report is None:
                row[split] = None
                continue
            classification = report["classification"]
            confusion = np.asarray(classification["confusion"], dtype=np.int64)
            metrics = classification["per_class"][index]
            if metrics["name"] != name:
                raise ValueError("Saved class ordering is incompatible")
            tp = int(confusion[index, index])
            support = int(confusion[index].sum())
            predicted = int(confusion[:, index].sum())
            row[split] = {
                "support": support,
                "predicted_support": predicted,
                "true_positives": tp,
                "false_negatives": support - tp,
                "false_positives": predicted - tp,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
            }
        rows.append(row)
    return rows


def confusion_matrix(result, split, kind="visible", *, normalized=False):
    """Return canonical labels and saved counts or true-row rates (NaN if unsupported)."""
    if split not in result.reports:
        raise ValueError(f"Unavailable evaluation split: {split}")
    report = result.reports[split]
    if kind == "visible":
        names, matrix = VISIBLE_CLASSES, report["classification"]["confusion"]
    elif kind in ("surface", "content"):
        dual = report.get("dual")
        if dual is None:
            return None
        names = SURFACE_CLASSES if kind == "surface" else CONTENT_CLASSES
        matrix = dual[f"{kind}_confusion"]
    else:
        raise ValueError("kind must be visible, surface or content")
    counts = np.asarray(matrix, dtype=np.int64)
    if counts.shape != (len(names), len(names)) or (counts < 0).any():
        raise ValueError("Invalid saved confusion matrix")
    if not normalized:
        return names, counts
    support = counts.sum(axis=1, keepdims=True)
    rates = np.full(counts.shape, np.nan, dtype=np.float64)
    np.divide(counts, support, out=rates, where=support != 0)
    return names, rates


def board_summary(report):
    """Summarize eligible board accuracies and distinct recognition/extraction counts."""
    board = report["board_metrics"]
    records = report["board_results"]
    distributions = []
    accuracies = []
    for record in records:
        slots = record["shape"][0] * record["shape"][1]
        valid, correct = record["supervised_cells"], record["correct_cells"]
        accuracy = correct / valid if valid else None
        if accuracy is not None:
            accuracies.append(accuracy)
        distributions.append({
            "split": record["split"],
            "sample_id": record["sample_id"],
            "shape": record["shape"],
            "cell_slots": slots,
            "valid_cells": valid,
            "invalid_slots": slots - valid,
            "errors": valid - correct,
            "accuracy": accuracy,
        })
    return {
        "cell_accuracy": board["cell_accuracy"],
        "mean_board_accuracy": board["mean_board_accuracy"],
        "exact_board_accuracy": board["exact_board_accuracy"],
        "boards_with_supervision": board["boards_with_supervision"],
        "complete_boards": board["complete_boards"],
        "incomplete_boards": board["incomplete_boards"],
        "exact_boards": board["exact_boards"],
        "accuracy_count": len(accuracies),
        "accuracy_min": min(accuracies) if accuracies else None,
        "accuracy_median": median(accuracies) if accuracies else None,
        "accuracy_max": max(accuracies) if accuracies else None,
        "boards": distributions,
    }


def metadata_categories(metadata):
    """Read recorded supplemental appearance and capture categories."""
    version = metadata.annotation["schema_version"]
    params = metadata.rendering.get("style_parameters", {})
    categories = {
        "dimensions": f"{metadata.rows}×{metadata.columns}",
        "font_family": params.get("font_family") or "unavailable",
    }
    if version != SCHEMA_VERSION:
        raise ValueError(f"Unsupported dataset schema version: {version!r}")
    provenance = metadata.provenance
    appearance = provenance["sampling"]["games"][0]["appearance"]
    mode = appearance["appearance_mode"]
    categories["color_mode"] = appearance.get("color_mode") or ("not applicable" if mode == "default" else "unavailable")
    categories["colorfulness"] = appearance.get("colorfulness") or ("not applicable" if mode == "default" else "unavailable")
    capture = provenance["capture_transform"]
    categories["capture_resampling"] = ("not applied" if tuple(capture.get("actual_scale", ())) == (1., 1.)
                                        else capture.get("resampling") or "unavailable")
    return categories


def grouped_metrics(report, metadata):
    """Return saved strata and supplemental groups computed with BoardMetrics semantics.

    ``metadata`` is aligned with report board_results and contains only evaluated boards.
    """
    records = report["board_results"]
    if len(records) != len(metadata):
        raise ValueError("Metadata and saved board counts differ")
    groups = defaultdict(lambda: defaultdict(_BoardTotals))
    for record, board in zip(records, metadata, strict=True):
        if (record["split"], record["sample_id"], record["board_id"], record["game_state_id"]) != (
                board.split, board.sample_id, board.board_id, board.game_state_id):
            raise ValueError("Metadata identity differs from saved evaluation")
        slots = board.rows * board.columns
        if record["shape"] != [board.rows, board.columns]:
            raise ValueError("Metadata dimensions differ from saved evaluation")
        for name, value in metadata_categories(board).items():
            groups[name][str(value)].add(slots, record["supervised_cells"], record["correct_cells"])
    supplemental = {}
    for name, entries in groups.items():
        supplemental[name] = {}
        for key, totals in entries.items():
            metric = totals.summarize()
            supplemental[name][key] = asdict(metric) | {
                "cell_accuracy": metric.cell_accuracy,
                "exact_board_accuracy": metric.exact_board_accuracy,
                "incomplete_boards": metric.incomplete_boards,
            }
    return {"saved": report["strata"], "supplemental": supplemental}
