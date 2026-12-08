"""Performance serialization, reconciliation, and derived timing calculations."""
import json
import math

import pytest

from grid_geometry.training.analysis import detailed_epoch_components, operation_rows, performance_totals
from grid_geometry.training.performance import Timings, empty_performance, load_performance, write_performance


def test_timing_accumulation_and_atomic_serialization(tmp_path, monkeypatch):
    monkeypatch.setattr("grid_geometry.training.performance.time.perf_counter", lambda: 5.0)
    timing = Timings()
    timing.add("retrieval", 3.0)
    timing.add("optimizer", 4.0, count=0)
    timing.add("optimizer", 4.5)
    split = timing.record(5.0)
    assert split["durations"] == {"retrieval": 2.0, "optimizer": 1.5, "other": 1.5}
    assert split["counts"]["optimizer"] == 1
    assert all(math.isfinite(value) and value >= 0 for value in split["durations"].values())
    data = empty_performance()
    data["epochs"].append({"epoch": 1, "train": split})
    write_performance(tmp_path, data)
    assert load_performance(tmp_path, 1) == data
    assert not (tmp_path / "performance.tmp").exists()
    assert json.loads((tmp_path / "performance.json").read_text())["schema_version"] == 1


def test_recovery_discards_future_and_duplicate_epochs(tmp_path):
    data = empty_performance()
    data["epochs"] = [{"epoch": 1}, {"epoch": 2}, {"epoch": 2}, {"epoch": 3}]
    data["invocations"] = [{"start_epoch": 0, "end_epoch": 3, "seconds": 10.0,
                            "breakdown": {"other": 10.0}, "status": "completed"}]
    write_performance(tmp_path, data)
    recovered = load_performance(tmp_path, 2)
    assert [row["epoch"] for row in recovered["epochs"]] == [1, 2]
    assert recovered["invocations"][0]["seconds"] is None
    assert recovered["invocations"][0]["status"] == "interrupted"
    assert load_performance(tmp_path / "missing", 2) is None


def test_operation_means_and_partial_epoch_coverage():
    performance = {"epochs": [
        {"epoch": 2, "train": {"seconds": 10.0,
         "durations": {"retrieval": 2.0, "optimizer": 3.0, "other": 5.0},
         "counts": {"retrieval": 4, "optimizer": 3}}},
        {"epoch": 3, "train": None},
    ]}
    rows, coverage = operation_rows(performance, "train")
    assert coverage == 1
    assert ("Optimizer operations", 3.0, 30.0, 1.0, 3) in rows
    assert ("Batch retrieval", 2.0, 20.0, 0.5, 4) in rows
    assert detailed_epoch_components(performance["epochs"][0]) is None
    assert operation_rows(None, "validation") == ([], 0)


def test_complete_epoch_breakdown_includes_only_actual_checkpoint_writes():
    row = {
        "complete_epoch_seconds": 20.0,
        "train": {"seconds": 10.0, "durations": {"retrieval": 2.0, "other": 8.0}},
        "validation": {"seconds": 3.0},
        "checkpoint_state_seconds": 1.0,
        "last_checkpoint_seconds": 2.0,
        "best_checkpoint_seconds": None,
        "history_seconds": 0.5,
        "summary_seconds": 0.5,
    }
    components = detailed_epoch_components(row)
    assert components["Checkpoint and artifacts"] == 4.0
    assert sum(components.values()) == pytest.approx(20.0)
    row["best_checkpoint_seconds"] = 1.0
    assert detailed_epoch_components(row)["Checkpoint and artifacts"] == 5.0


def test_throughput_uses_processed_samples_not_mean_rates():
    history = [
        {"train": {"samples": 10, "seconds": 2}, "validation": {"samples": 3, "seconds": 1}},
        {"train": {"samples": 20, "seconds": 8}, "validation": {"samples": 6, "seconds": 2}},
    ]
    result = performance_totals(history)
    assert result["samples_per_second"]["train"] == 3.0
    assert result["samples_per_second"]["validation"] == 3.0
    assert result["epoch_seconds"] is None
