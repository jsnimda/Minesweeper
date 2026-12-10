"""Reporting and selection contracts on compact, synthetic CPU predictions."""

from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.evaluation_diagnostics import (confusion_examples, confusion_pairs, false_negatives,
                                                       false_positives, representative_boards, worst_boards)
from cell_recognition.evaluation_predictions import SavedPredictions
from cell_recognition.evaluation_reporting import (aggregate_table, board_summary, classification_table,
                                                     confusion_matrix, grouped_metrics, metadata_categories)
from cell_recognition.labels import VISIBLE_CLASSES
from cell_recognition.metrics import _BoardTotals, _classification_metrics


@pytest.fixture
def saved():
    true = np.array([1, 1, 2, 9, 1, 2, 9, 9, 1, 2, 9, 9], dtype=np.int8)
    pred = np.array([2, 2, 1, 9, 2, 2, 9, 9, 1, 2, 9, 9], dtype=np.int8)
    valid = np.array([1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=bool)
    arrays = {
        "split": np.array(["test"] * 3),
        "sample_id": np.array(["a", "b", "c"]),
        "board_id": np.array(["board-a", "board-b", "board-c"]),
        "game_state_id": np.array(["state-a", "state-b", "state-c"]),
        "shape": np.array([[2, 2]] * 3, dtype=np.int32),
        "offsets": np.array([0, 4, 8, 12], dtype=np.int64),
        "visible_true": true,
        "visible_pred": pred,
        "extraction_valid": valid,
        "confidence": np.array([.99, .98, .97, .7, .80, .7, .7, .9, .5, .5, .5, .5], dtype=np.float32),
    }
    confusion = np.zeros((len(VISIBLE_CLASSES), len(VISIBLE_CLASSES)), dtype=np.int64)
    np.add.at(confusion, (true[valid], pred[valid]), 1)
    classification = asdict(_classification_metrics(confusion))
    for key in ("hidden_as_empty", "empty_as_hidden"):
        entry = classification[key]
        entry["rate"] = entry["count"] / entry["support"] if entry["support"] else None
    totals = _BoardTotals()
    records = []
    for i, name in enumerate(("a", "b", "c")):
        start = i * 4
        mask = valid[start:start + 4]
        supervised = int(mask.sum())
        correct = int(((true[start:start + 4] == pred[start:start + 4]) & mask).sum())
        totals.add(4, supervised, correct)
        records.append({"split": "test", "sample_id": name, "board_id": "board-" + name,
                        "game_state_id": "state-" + name, "shape": [2, 2],
                        "supervised_cells": supervised, "correct_cells": correct})
    board = totals.summarize()
    report = {"num_boards": 3, "supervised_cells": 7, "mean_loss": .5, "visible_nll": .5,
              "classification": classification, "board_results": records, "strata": {},
              "board_metrics": asdict(board) | {"cell_accuracy": board.cell_accuracy,
                                                "exact_board_accuracy": board.exact_board_accuracy,
                                                "incomplete_boards": board.incomplete_boards}}
    return SavedPredictions(arrays), report


def test_test_only_summary_classes_and_unsupported_rows(saved):
    predictions, report = saved
    result = SimpleNamespace(reports={"test": report}, predictions={"test": predictions})
    rows = aggregate_table(result)
    assert rows[0] == {"split": "val", "available": False}
    assert rows[1]["invalid_slots"] == 5 and rows[1]["surface_loss"] is None
    classes = classification_table(result)
    assert [row["class"] for row in classes] == list(VISIBLE_CLASSES)
    assert classes[1]["test"]["false_negatives"] == 3 and classes[1]["val"] is None
    labels, rates = confusion_matrix(result, "test", normalized=True)
    assert labels == VISIBLE_CLASSES and np.isnan(rates[0]).all()
    assert rates[1, 2] == 1
    assert confusion_matrix(result, "test", "surface") is None
    both = SimpleNamespace(reports={"val": report, "test": report})
    assert all(row["available"] for row in aggregate_table(both))


def test_failures_direction_diversity_and_zero_limit(saved):
    predictions, _ = saved
    fn = false_negatives(predictions, "one", limit=2)
    assert (fn.support, fn.total, fn.affected_boards, fn.rate) == (3, 3, 2, 1)
    assert [(item.sample_id, item.column) for item in fn.examples] == [("a", 0), ("b", 0)]
    zero = false_negatives(predictions, "one", limit=0)
    assert zero.total == 3 and not zero.examples
    fp = false_positives(predictions, "two", limit=10)
    assert fp.total == 3 and fp.support == 4 and fp.rate == .25
    assert false_negatives(predictions, "eight").rate is None
    pairs = confusion_pairs(predictions)
    assert [(row["true_class"], row["predicted_class"], row["count"]) for row in pairs] == [
        ("one", "two", 3), ("two", "one", 1),
    ]
    assert confusion_examples(predictions, "two", "one").total == 1
    with pytest.raises(ValueError):
        false_negatives(predictions, "invalid")


def test_board_denominators_and_rankings(saved):
    _, report = saved
    summary = board_summary(report)
    assert summary["accuracy_count"] == 2 and summary["incomplete_boards"] == 2
    assert summary["complete_boards"] == 1 and summary["exact_board_accuracy"] == 0
    assert worst_boards(report, "accuracy")["examples"][0]["sample_id"] == "a"
    assert worst_boards(report, "errors")["examples"][0]["errors"] == 3
    assert [row["sample_id"] for row in worst_boards(report, "incomplete")["examples"]] == ["c", "b"]
    assert worst_boards(report, "incomplete", limit=0)["total"] == 2


def _metadata(name, *, appearance="mixed", color="dark", colorfulness="vivid"):
    source = {"board_id": "board-" + name, "game_state_id": "state-" + name,
              "x_edges": [0, 10, 20], "y_edges": [0, 10, 20],
              "image_size": [20, 20],
              "rendering": {"style": "classic", "native_size": [20, 20],
                            "style_parameters": {"font_family": "Example", "pitch_x": 10, "pitch_y": 10, "gap": 0}}}
    provenance = {"sampling": {"games": [{"appearance": {"appearance_mode": appearance,
                                                                  "color_mode": color, "colorfulness": colorfulness}}]},
                  "capture_transform": {"resampling": "LANCZOS"}}
    return SimpleNamespace(split="test", sample_id=name, board_id=source["board_id"],
                           game_state_id=source["game_state_id"], rows=2, columns=2,
                           rendering=source["rendering"], provenance=provenance,
                           annotation={"schema_version": 5, "source": source})


def test_current_metadata_and_supplemental_groups(saved):
    predictions, report = saved
    metadata = [_metadata("a"), _metadata("b", color=None, colorfulness=None), _metadata("c", appearance="default", color=None, colorfulness=None)]
    assert metadata_categories(metadata[1])["color_mode"] == "unavailable"
    assert metadata_categories(metadata[2])["color_mode"] == "not applicable"
    assert metadata_categories(metadata[0])["colorfulness"] == "vivid"
    assert metadata_categories(metadata[1])["colorfulness"] == "unavailable"
    assert metadata_categories(metadata[2])["colorfulness"] == "not applicable"
    assert metadata_categories(metadata[0])["capture_resampling"] == "LANCZOS"
    unavailable = _metadata("unavailable")
    unavailable.provenance["capture_transform"].pop("resampling")
    unavailable.rendering["style_parameters"].pop("font_family")
    assert metadata_categories(unavailable)["capture_resampling"] == "unavailable"
    assert metadata_categories(unavailable)["font_family"] == "unavailable"
    groups = grouped_metrics(report, metadata)["supplemental"]
    assert groups["color_mode"]["dark"]["boards"] == 1
    assert groups["color_mode"]["unavailable"]["complete_boards"] == 0
    assert groups["dimensions"]["2×2"]["exact_board_accuracy"] == 0
    representative = representative_boards(predictions, metadata, random_examples=0)
    assert set(example["sample_id"] for example in representative["examples"]) <= {"a", "b", "c"}
    assert "color_mode: light" in representative["unavailable"]
    light = [_metadata("a"), _metadata("b", color="light"), _metadata("c")]
    representative = representative_boards(predictions, light, random_examples=0)
    reasons = {reason for example in representative["examples"] for reason in example["reasons"]}
    assert {"appearance: mixed", "color_mode: dark", "color_mode: light", "style: classic",
            "smallest actual pitch", "largest actual pitch", "smallest board size", "largest board size"} <= reasons
    assert "appearance: default" in representative["unavailable"]


@pytest.mark.parametrize("version", [1, 2])
def test_supplemental_groups_reject_historical_schema(version):
    metadata = _metadata("old")
    metadata.annotation["schema_version"] = version
    with pytest.raises(ValueError, match="Unsupported dataset schema version"):
        metadata_categories(metadata)


def test_factorized_saved_confusions_respect_supervision_masks(saved):
    predictions, report = saved
    arrays = predictions.arrays
    surface_true = np.array([0, -1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0], dtype=np.int8)
    surface_pred = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.int8)
    surface_valid = surface_true >= 0
    content_true = arrays["visible_true"]
    content_pred = arrays["visible_pred"]
    from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES
    surface = np.zeros((len(SURFACE_CLASSES), len(SURFACE_CLASSES)), dtype=np.int64)
    content = np.zeros((len(CONTENT_CLASSES), len(CONTENT_CLASSES)), dtype=np.int64)
    mask = arrays["extraction_valid"]
    usable = mask & surface_valid
    np.add.at(surface, (surface_true[usable], surface_pred[usable]), 1)
    np.add.at(content, (content_true[mask], content_pred[mask]), 1)
    report["dual"] = {"surface_confusion": surface.tolist(), "content_confusion": content.tolist()}
    result = SimpleNamespace(reports={"test": report})
    _, surface_result = confusion_matrix(result, "test", "surface")
    _, content_result = confusion_matrix(result, "test", "content")
    assert surface_result.sum() == 6 and content_result.sum() == 7
    np.testing.assert_array_equal(surface_result, surface)
    np.testing.assert_array_equal(content_result, content)


def test_confusion_html_marks_unavailable_rows(saved):
    from cell_recognition.evaluation_visualize import show_confusion

    _, report = saved
    html = show_confusion(SimpleNamespace(reports={"test": report}), "test", normalized=True)
    assert "True / predicted" in html and "—" in html


def test_capture_category_counts_noop_as_not_applied():
    metadata = _metadata("noop")
    metadata.provenance["capture_transform"]["actual_scale"] = [1., 1.]
    assert metadata_categories(metadata)["capture_resampling"] == "not applied"
    metadata.provenance["capture_transform"]["actual_scale"] = [.99, 1.]
    assert metadata_categories(metadata)["capture_resampling"] == "LANCZOS"
