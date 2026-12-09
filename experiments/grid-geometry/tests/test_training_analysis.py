"""Saved training analysis calculations."""
import math

import pytest

from grid_geometry.training.analysis import history_rows, metric_value, performance_totals, selected_epochs, side_rows


def test_regional_history_allows_legacy_and_new_epochs():
    old = {"validation": {"metrics": {"all": {"iou": .9}}}}
    new = {"validation": {"metrics": {"all": {
        "iou": .95,
        "occupancy_regions": {"critical": {"iou": .6, "bce_mean": .2},
                              "noncritical": {"iou": .98, "bce_mean": .1}},
        "occupancy_balanced_bce": .15,
    }}}}
    assert metric_value(old, "validation", "critical_iou") is None
    assert metric_value(old, "validation", "iou") == .9
    assert metric_value(new, "validation", "critical_iou") == .6
    assert metric_value(new, "validation", "noncritical_bce_mean") == .1
    assert metric_value(new, "validation", "occupancy_balanced_bce") == .15


def test_best_and_final_epochs_preserve_missing_metrics():
    history = [
        {
            "epoch": 1,
            "train": {"metrics": {"all": {"loss": 2.0}}},
            "validation": {"metrics": {"all": {
                "loss": 1.0,
                "phase_mae_radians_x": math.pi / 2,
                "boundary_sides": {"left": {"precision": None, "recall": 0.75}},
            }}},
        },
        {
            "epoch": 2,
            "train": {"metrics": {"all": {"loss": 0.9}}},
            "validation": {"metrics": {"all": {"loss": 1.2}}},
        },
    ]
    best, final = selected_epochs(history, 1)
    assert best is history[0] and final is history[1]
    assert history_rows(history, 1)[0] == ("Total loss", 2.0, 1.0, 0.9, 1.2)
    assert metric_value(best, "validation", "phase_mae_radians_x") == pytest.approx(25.0)
    assert metric_value(final, "validation", "phase_mae_radians_x") is None
    assert ("Left", "validation", "Recall", 0.75, None) in side_rows(history, 1)
    assert selected_epochs(history, 9) == (None, history[1])
    assert selected_epochs([], 1) == (None, None)


def test_performance_uses_counts_and_durations_and_requires_complete_intervals():
    history = [
        {
            "epoch": 1,
            "performance": {"epoch_seconds": 7.0},
            "train": {"seconds": 2.0, "samples": 20, "successful_updates": 2, "skipped_updates": 0},
            "validation": {"seconds": 1.0, "samples": 5},
        },
        {
            "epoch": 2,
            "performance": {"epoch_seconds": 8.0},
            "train": {"seconds": 4.0, "samples": 20, "successful_updates": 2, "skipped_updates": 1},
            "validation": {"seconds": 2.0, "samples": 5},
        },
    ]
    totals = performance_totals(history)
    assert totals["epoch_seconds"] == 15.0
    assert totals["samples_per_second"]["train"] == pytest.approx(40 / 6)
    assert totals["samples_per_second"]["validation"] == pytest.approx(10 / 3)
    assert totals["other_epoch_overhead_seconds"] == 6.0
    assert totals["successful_updates"] == 4
    assert totals["skipped_updates"] == 1
    del history[1]["train"]["seconds"]
    totals = performance_totals(history)
    assert totals["samples_per_second"]["train"] is None
    assert totals["other_epoch_overhead_seconds"] is None
    assert performance_totals([])["epoch_seconds"] is None
