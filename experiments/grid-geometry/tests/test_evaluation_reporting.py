import math

import pytest

from grid_geometry.evaluation.reporting import (
    dimension_recovery,
    equivalent_boundary_summary,
    grouped_evaluation,
    interval_label,
    performance_summary,
    recognition_summary,
    target_prediction_summary,
)


def record(name, *, positive=True, complete=True, local_correct=True, accepted=False, global_correct=None,
           rows=None, columns=None):
    global_result = {"accepted": accepted, "local_accepted": accepted, "correct": global_correct}
    if rows is not None:
        global_result["rows_correct"] = rows
    if columns is not None:
        global_result["columns_correct"] = columns
    return {
        "sample_id": name,
        "positive": positive,
        "complete": complete,
        "local_accepted": accepted,
        "local_correct": local_correct,
        "local_geometry_correct": local_correct,
        "global": global_result,
    }


def test_target_metrics_missing_and_phase_conversion():
    summary = target_prediction_summary({"target_metrics": {"all": {
        "phase_mae_radians_x": math.pi,
        "phase_mae_radians_y": None,
        "boundary_sides": {"left": {"precision": None, "recall": .25}},
    }}})
    assert summary["phase_displacement_percent_pitch_x"] == pytest.approx(50)
    assert summary["phase_displacement_percent_pitch_y"] is None
    assert summary["loss"] is None
    assert summary["occupancy_confusion"] is None
    assert summary["boundary_sides"]["left"] == {"precision": None, "recall": .25}
    assert summary["boundary_sides"]["right"]["precision"] is None


def test_dimension_denominators_and_joint_recovery():
    records = [
        record("a", accepted=True, global_correct=True, rows=True, columns=True),
        record("b", global_correct=False, rows=True, columns=False),
        record("c", global_correct=False, rows=False, columns=True),
        record("d", global_correct=True, rows=True, columns=True),
        record("e"),
        record("partial", complete=False),
    ]
    result = dimension_recovery(records)
    assert result["eligible_complete"] == 5
    assert result["recovered_geometry"] == 4
    assert result["rows"]["conditional_on_recovered"] == {"numerator": 3, "denominator": 4, "rate": .75}
    assert result["columns"]["all_complete"] == {"numerator": 3, "denominator": 5, "rate": .6}
    assert result["joint"]["all_complete"] == {"numerator": 2, "denominator": 5, "rate": .4}
    assert result["joint"]["accepted_all_complete"] == {"numerator": 1, "denominator": 5, "rate": .2}
    assert dimension_recovery([record("old", global_correct=True)])["joint"] is None
    assert dimension_recovery([])["joint"]["all_complete"]["rate"] is None


def test_correct_rejected_and_incorrect_hypotheses_are_distinct():
    records = [record("a", local_correct=True), record("b", local_correct=False),
               record("c", local_correct=None)]
    local = recognition_summary(records)["local_lattice"]
    assert local["correct_rejected"] == 1
    assert local["incorrect_hypothesis"] == 1
    assert local["unavailable_hypothesis"] == 1
    assert local["correct_accepted"]["numerator"] == 0


def test_equivalent_boundaries_count_rejected_as_misses():
    item = record("a", accepted=False)
    item["equivalent_boundaries"] = {"sides": {
        side: {"predicted": 1, "correct": True, "line_correct": True, "error_px": .5, "error_cells": .05}
        for side in ("left", "right", "top", "bottom")
    }}
    result = equivalent_boundary_summary([item])
    assert result["hypothesis"]["recall"] == {"numerator": 4, "denominator": 4, "rate": 1}
    assert result["accepted"]["recall"] == {"numerator": 0, "denominator": 4, "rate": 0}
    assert result["accepted"]["precision"]["rate"] is None
    assert equivalent_boundary_summary([record("legacy")]) is None


@pytest.mark.parametrize("value,expected", [
    (10, "[10, 20)"),
    (20, "[20, 30]"),
    (20 - 1e-8, "[20, 30]"),
    (30 + 1e-8, "[20, 30]"),
    (30.01, "Out of range"),
    (float("nan"), "Invalid"),
    (None, "Unavailable"),
])
def test_interval_endpoints(value, expected):
    assert interval_label(value, [(10, 20), (20, 30)]) == expected


def test_grouping_uses_positive_pitch_and_evaluated_subset_only():
    config = {"sampling": {"observation": {"pitch_distribution": [[[10, 20], 1], [[20, 30], 1]]}}}
    records = [record("a", accepted=True, global_correct=True, rows=True, columns=True),
               record("b", positive=False, complete=None, local_correct=None)]
    metadata = {
        "a": {"objective": "boundary", "effective_pitch_x": 19.9, "known_pixel_fraction": .8},
        "b": {"objective": "hard_negative", "observation_intent": {"reference_pitch": 15}},
        "unevaluated": {"objective": "boundary", "effective_pitch_x": 19},
    }
    groups = grouped_evaluation(records, metadata, config)
    pitch = groups["Positive horizontal pitch interval (px)"]
    assert pitch["[10, 20)"]["samples"] == 1
    assert pitch["Not applicable (negative)"]["samples"] == 1
    assert pitch["[10, 20)"]["counts"]["Complete board recall"] == (1, 1)
    assert groups["Sampling objective"]["hard_negative"]["counts"]["Negative false acceptance rate"] == (0, 1)
    assert grouped_evaluation([], metadata, config) == {}


def test_pitch_groups_follow_numeric_policy_order():
    config = {"sampling": {"observation": {"pitch_distribution": [
        [[20, 30], 1], [[4, 8], 1], [[8, 20], 1],
    ]}}}
    records = [record("a"), record("b"), record("c"), record("negative", positive=False)]
    metadata = {
        "a": {"effective_pitch_x": 21},
        "b": {"effective_pitch_x": 5},
        "c": {"effective_pitch_x": 9},
        "negative": {},
    }
    groups = grouped_evaluation(records, metadata, config)["Positive horizontal pitch interval (px)"]
    assert list(groups) == ["[4, 8)", "[8, 20)", "[20, 30]", "Not applicable (negative)"]


def test_performance_summary_preserves_scope_and_zero_denominators():
    assert performance_summary(None) is None
    result = performance_summary({
        "semantics": "host time", "seconds": 10, "samples": 2,
        "samples_per_second": .2, "durations": {"inference": 4, "overhead": 6},
    })
    assert result["semantics"] == "host time"
    assert result["operations"]["inference"] == {"seconds": 4, "percent": 40, "seconds_per_sample": 2}
    empty = performance_summary({"seconds": 0, "samples": 0, "durations": {"overhead": 0}})
    assert empty["operations"]["overhead"]["percent"] is None
    assert empty["operations"]["overhead"]["seconds_per_sample"] is None


def test_compact_protocol_does_not_report_legacy_extent_metrics_even_for_negatives():
    for positive in (True, False):
        item = {
            "sample_id": "compact",
            "positive": positive,
            "complete": False,
            "local_accepted": positive,
            "local_correct": True if positive else None,
            "local_policy": "compact_lattice_and_physical_sides",
        }
        summary = recognition_summary([item])
        assert summary["local_geometry"] is None
        assert summary["equivalent_boundaries"] is None
        assert summary["complete_board"] is None
        assert "Local geometry recall" not in summary["counts"]
        assert summary["local_lattice"]["correct_accepted"]["numerator"] == int(positive)
