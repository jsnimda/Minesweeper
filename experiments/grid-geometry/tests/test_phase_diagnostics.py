from grid_geometry.evaluation.diagnostics import failure_selection, representative_selection
from grid_geometry.evaluation.reporting import grouped_recognition


def record(name, *, correct=None, accepted=False, complete=True, positive=True):
    return {
        "sample_id": name,
        "positive": positive,
        "complete": complete,
        "category": "complete" if positive else "negative",
        "local_correct": correct,
        "local_geometry_correct": correct,
        "local_accepted": accepted,
        "global": {"accepted": accepted, "local_accepted": accepted, "correct": correct},
    }


def test_selection_distinguishes_unknown_and_is_deterministic():
    records = [record("a", correct=False, accepted=True), record("b", correct=None, accepted=True),
               record("c", correct=True, accepted=False)]
    metadata = {r["sample_id"]: {"category": "complete", "geometry": {"pitch_x": 10}} for r in records}
    assert [r["sample_id"] for r in failure_selection(records, metadata, "lattice_incorrect")] == ["a"]
    assert [r["sample_id"] for r in failure_selection(records, metadata, "complete_rejected")] == ["c"]
    assert failure_selection(records, metadata, "partial") == []
    a, missing = representative_selection(records, metadata, seed=7, random_examples=2)
    assert (a, missing) == representative_selection(records, metadata, seed=7, random_examples=2)
    assert set(a) <= {r["sample_id"] for r in records}
    assert "hard_negative" in missing


def test_group_denominators_and_missing_metadata():
    records = [record("a", correct=True, accepted=True), record("b", correct=False, complete=False),
               record("c", positive=False)]
    groups = grouped_recognition(records, {r["sample_id"]: {} for r in records}, lambda m: m.get("style"))
    item = groups["Unavailable"]
    assert item["samples"] == 3
    assert item["counts"]["Local lattice recall"] == (1, 2)
    assert item["counts"]["Complete board recall"] == (1, 1)
