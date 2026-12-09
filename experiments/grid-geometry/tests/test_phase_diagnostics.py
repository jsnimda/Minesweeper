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


def test_rejected_correct_incorrect_and_missing_are_separate():
    records = [record("correct", correct=True), record("incorrect", correct=False),
               record("missing", correct=None), record("accepted", correct=False, accepted=True)]
    metadata = {r["sample_id"]: {} for r in records}
    expected = {
        "complete_rejected": ["correct"],
        "lattice_rejected": ["correct"],
        "lattice_incorrect_rejected": ["incorrect"],
        "lattice_missing": ["missing"],
        "complete_missing": ["missing"],
        "geometry_incorrect": ["accepted"],
        "complete_incorrect": ["accepted"],
    }
    for category, names in expected.items():
        assert [r["sample_id"] for r in failure_selection(records, metadata, category)] == names


def test_negative_and_partial_false_acceptance_are_distinct():
    ordinary = record("ordinary", positive=False, complete=None, accepted=True)
    ordinary["category"] = "negative"
    hard = record("hard", positive=False, complete=None, accepted=True)
    hard["category"] = "hard_negative"
    partial = record("partial", complete=False, accepted=True)
    local_only = record("local", complete=False, accepted=True)
    local_only["global"]["accepted"] = False
    records = [ordinary, hard, partial, local_only]
    metadata = {r["sample_id"]: {} for r in records}
    for category, name in (("negative", "ordinary"), ("hard_negative", "hard"), ("partial", "partial")):
        assert [r["sample_id"] for r in failure_selection(records, metadata, category)] == [name]
    assert failure_selection([], {}, "partial") == []


def test_selections_ignore_unevaluated_metadata():
    records = [record("evaluated", correct=False, accepted=True)]
    metadata = {
        "evaluated": {"category": "complete", "geometry": {"pitch_x": 10}},
        "unevaluated": {"category": "hard_negative"},
    }
    chosen, _ = representative_selection(records, metadata, random_examples=5)
    assert set(chosen) == {"evaluated"}
    assert [r["sample_id"] for r in failure_selection(records, metadata, "lattice_incorrect")] == ["evaluated"]


def test_disabled_gallery_skips_preparation_and_reports_qualifying_count(monkeypatch, capsys):
    from types import SimpleNamespace
    from grid_geometry.evaluation import diagnostics

    def forbidden(*args, **kwargs):
        raise AssertionError("disabled gallery must not prepare predictions")
    monkeypatch.setattr(diagnostics, "PhaseDataset", forbidden)
    monkeypatch.setattr(diagnostics, "select_device", forbidden)
    monkeypatch.setattr(diagnostics, "load_checkpoint_model", forbidden)
    records = [record("a"), record("b")]
    metadata = {r["sample_id"]: {} for r in records}
    gallery = diagnostics.DiagnosticGallery(SimpleNamespace(), records, metadata, "test", "cuda", visualize=False)
    gallery.show(records, limit=1)
    output = capsys.readouterr().out
    assert "Qualifying samples: 2; showing 1" in output
    assert "a: ;" not in output
    assert "sampling objective: unavailable; realized crop category: unavailable" in output
    assert gallery.model is None


def test_gallery_and_reporting_agree_on_other_partial(capsys):
    from types import SimpleNamespace
    from grid_geometry.evaluation.diagnostics import DiagnosticGallery, crop_category
    from grid_geometry.evaluation.reporting import grouped_evaluation

    item = record("000007")
    metadata = {"000007": {
        "objective": "boundary",
        "category": "boundary",
        "preprocessing": {"truncated_sides": {
            "left": True, "right": False, "top": False, "bottom": False,
        }},
    }}
    assert crop_category(metadata["000007"]) == "other partial"
    assert "other partial" in grouped_evaluation([item], metadata, {})["Realized crop category"]
    gallery = DiagnosticGallery(SimpleNamespace(), [item], metadata, "test", "cpu", visualize=False)
    gallery.show([item])
    assert "000007; sampling objective: boundary; realized crop category: other partial" in capsys.readouterr().out


def test_gallery_reuses_selected_prediction(monkeypatch):
    from types import SimpleNamespace
    from grid_geometry.evaluation import diagnostics
    from IPython import display as ipython_display

    calls = []
    class Dataset:
        names = ["a"]
        def __init__(self, *args, **kwargs):
            pass
        def load_sample(self, index):
            calls.append(index)
            return object()
    class Model:
        def to(self, device):
            return self
        def eval(self):
            return self
    monkeypatch.setattr(diagnostics, "PhaseDataset", Dataset)
    monkeypatch.setattr(diagnostics, "select_device", lambda device: "cpu")
    axis = object()
    figure = SimpleNamespace(axes=[axis])
    plots, overlays, displayed = [], [], []
    def plot(*args, **kwargs):
        plots.append((args, kwargs))
        return figure
    monkeypatch.setattr(diagnostics, "plot_sample", plot)
    monkeypatch.setattr(diagnostics, "overlay_saved_global", lambda ax, saved: overlays.append((ax, saved)))
    monkeypatch.setattr(diagnostics.plt, "close", lambda figure: None)
    monkeypatch.setattr(ipython_display, "display", lambda figure: displayed.append(figure))
    item = record("a")
    gallery = diagnostics.DiagnosticGallery(SimpleNamespace(dataset_root="data", model=Model()), [item], {"a": {}}, "test", "cpu")
    # A historical record has no joint reconstruction diagnostics.
    assert "joint_boundary" not in item["global"]
    gallery.show([item], limit=1)
    gallery.show([item], limit=1)
    assert calls == [0]
    assert len(plots) == 1
    assert overlays == [(axis, item["global"])]
    assert displayed == [figure, figure]
    assert gallery.figures["a"] is figure


def test_bounded_representatives_prioritize_diversity_and_keep_reasons():
    from grid_geometry.evaluation.diagnostics import bounded_representatives

    selected = {
        "random": ["random"],
        "complete": ["complete", "random"],
        "interior": ["interior"],
        "side": ["side"],
        "corner": ["corner"],
        "negative": ["negative"],
        "hard": ["hard_negative"],
    }
    result = bounded_representatives(selected, 5)
    assert list(result) == ["complete", "interior", "side", "negative", "hard"]
    assert result["complete"] == ["complete", "random"]
    assert bounded_representatives(selected, 5) == result
    assert bounded_representatives(selected, 0) == {}


def test_failure_selection_deduplicates_and_retains_reasons():
    import pytest
    from grid_geometry.evaluation.diagnostics import select_failure_examples

    a, b, c = ({"sample_id": name} for name in ("a", "b", "c"))
    groups = {"first": [a, b], "second": [a, c]}
    assert select_failure_examples(groups, ("first", "second"), 2) == {
        "a": ["first", "second"],
        "b": ["first"],
        "c": ["second"],
    }
    assert select_failure_examples(groups, (), 3) == {}
    with pytest.raises(ValueError):
        select_failure_examples(groups, ("missing",), 1)
    with pytest.raises(ValueError):
        select_failure_examples(groups, ("first",), -1)


def test_joint_gallery_concise_and_optional_details(capsys):
    from types import SimpleNamespace
    from grid_geometry.evaluation.diagnostics import DiagnosticGallery

    item = record("joint")
    item["global"]["joint_boundary"] = {
        "candidate": {"rows": 2, "columns": 3, "score": .8},
        "accepted_dimensions": None,
        "sides": {},
        "alternative": {"indices": [1, 2, 3, 4]},
        "score_margin": .1,
    }
    gallery = DiagnosticGallery(SimpleNamespace(), [item], {"joint": {}}, "test", "cpu", visualize=False)
    gallery.show([item])
    output = capsys.readouterr().out
    assert "candidate dimensions" in output and "ambiguity margin" in output
    assert "Saved reconstruction details" not in output
    detailed = DiagnosticGallery(SimpleNamespace(), [item], {"joint": {}}, "test", "cpu", visualize=False, detailed=True)
    detailed.show([item])
    assert "Saved reconstruction details" in capsys.readouterr().out
