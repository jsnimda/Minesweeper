from dataclasses import replace
from copy import deepcopy

import numpy as np
import pytest

from cell_recognition.comparison import (
    BoardPredictions, ComparisonCollector, check_compatibility, compare_predictions,
    strong_palette_categories, surface_ambiguity, surface_presence,
)
from cell_recognition.dataset.schema import label_contract
from cell_recognition.labels import VISIBLE_CLASSES
from cell_recognition.metrics import _classification_metrics


def board(sample_id, predictions, *, valid=(True, True)):
    return BoardPredictions(
        "test", sample_id, f"board-{sample_id}", f"game-{sample_id}", (1, 2),
        np.array([0, 0]), np.array([0, 1]), np.array([0, 1]),
        np.array(valid, dtype=bool), np.array(predictions),
    )


def test_pair_by_identity_and_count_transitions():
    earlier = [board("a", [1, 1]), board("b", [0, 1]), board("c", [0, 1])]
    later = [board("c", [0, 1]), board("b", [1, 1]), board("a", [0, 1])]
    result = compare_predictions(earlier, later)
    assert (result.both_correct, result.corrected, result.regressed, result.both_incorrect) == (4, 1, 1, 0)
    assert (result.improved_boards, result.unchanged_boards, result.regressed_boards) == (1, 1, 1)
    assert result.mean_difference == 0
    assert result.median_difference == 0
    assert sum(x.supervised for x in result.boards) == 6
    assert result.corrected - result.regressed == sum(x.later_correct - x.earlier_correct for x in result.boards)


@pytest.mark.parametrize("field,value", [
    ("rows", np.array([0, 1])),
    ("columns", np.array([1, 0])),
    ("targets", np.array([1, 1])),
    ("valid", np.array([True, False])),
    ("board_id", "different"),
])
def test_rejects_mismatched_observations(field, value):
    original = board("a", [0, 1])
    with pytest.raises(ValueError):
        compare_predictions([original], [replace(original, **{field: value})])


def test_empty_supervision_is_unavailable_and_excluded():
    item = board("a", [0, 1], valid=(False, False))
    result = compare_predictions([item], [item])
    assert result.excluded_boards == 1
    assert result.mean_difference is None and result.median_difference is None
    assert result.boards[0].difference is None
    assert result.unchanged_boards == 0


def test_both_incorrect_and_nonzero_board_difference():
    first = board("a", [1, 0])
    second = board("a", [0, 0])
    result = compare_predictions([first], [second])
    assert (result.both_correct, result.corrected, result.regressed, result.both_incorrect) == (0, 1, 0, 1)
    assert result.mean_difference == result.median_difference == 0.5
    assert result.improved_boards == 1


def test_rejects_missing_and_duplicate_identities():
    item = board("a", [0, 1])
    with pytest.raises(ValueError, match="identities"):
        compare_predictions([item], [])
    with pytest.raises(ValueError, match="Duplicate"):
        compare_predictions([item, item], [item])


def test_surface_ambiguity_preserves_other_predictions_and_missing_support():
    confusion = np.zeros((len(VISIBLE_CLASSES), len(VISIBLE_CLASSES)), dtype=np.int64)
    hidden = VISIBLE_CLASSES.index("hidden")
    empty = VISIBLE_CLASSES.index("revealed_empty")
    other = next(i for i in range(len(VISIBLE_CLASSES)) if i not in (hidden, empty))
    confusion[hidden, hidden] = 1
    confusion[hidden, other] = 1
    result = surface_ambiguity(_classification_metrics(confusion))
    assert result.hidden_support == 2 and result.empty_support == 0
    assert result.hidden_recall == 0.5 and result.empty_recall is None
    assert result.hidden_as_empty == 0 and result.empty_as_hidden is None
    assert result.restricted_accuracy == 0.5
    assert surface_ambiguity(_classification_metrics(np.zeros_like(confusion))).restricted_accuracy is None


def test_palette_categories_use_saved_provenance_and_allow_historical_data():
    assert strong_palette_categories({}) == (None, None)
    assert strong_palette_categories({"strong_palette": {
        "realized_relationship": "covered_darker", "digit_mode": "monochrome",
    }}) == ("covered_darker", "monochrome")


@pytest.mark.parametrize("surface,supervised,extracted,expected", [
    ([0, 1], [True, True], [True, True], "both"),
    ([0, -1], [True, False], [True, True], "unrevealed_only"),
    ([0, 1], [True, True], [False, True], "revealed_only"),
    ([-1, 1], [False, True], [True, False], "unknown"),
])
def test_surface_presence_uses_both_masks(surface, supervised, extracted, expected):
    assert surface_presence(surface, supervised, extracted) == expected


def test_surface_presence_rejects_invalid_supervised_target():
    with pytest.raises(ValueError, match="surface target"):
        surface_presence([-1], [True], [True])


@pytest.fixture
def compatibility_inputs():
    manifest = dict(dataset_name="smoke", schema_version=1, config_sha256="abc",
                    evaluation_policy="policy", provenance={"source": "fixture"}, labels=label_contract())
    identity = {key: manifest[key] for key in ("dataset_name", "schema_version", "config_sha256", "evaluation_policy", "provenance")}
    identity.update(manifest_sha256="manifest", inventory_sha256="inventory", split_counts={"train": 2, "val": 1})
    first = dict(architecture="a", labels=label_contract(), preprocessing={"height": 32},
                 dataset=identity, config={"seed": 42}, epoch=2, completed_epochs=3)
    second = deepcopy(first)
    second["architecture"] = "b"
    return {"a": first, "b": second}, {"a": "a", "b": "b"}, manifest, identity


def test_compatibility_and_noncontrolled_differences(compatibility_inputs):
    states, architectures, manifest, identity = compatibility_inputs
    result = check_compatibility(states, architectures, manifest, identity)
    assert result["controlled"] and all(result["evaluation_matches_training"].values())
    states["b"]["config"]["seed"] = 9
    states["b"]["dataset"]["inventory_sha256"] = "other"
    result = check_compatibility(states, architectures, manifest, identity)
    assert not result["controlled"]
    assert set(result["differences"]["b"]) == {"seed", "training_dataset_identity"}
    assert not result["evaluation_matches_training"]["b"]


@pytest.mark.parametrize("field", ["labels", "preprocessing", "dataset", "architecture"])
def test_compatibility_rejects_invalid_contracts(compatibility_inputs, field):
    states, architectures, manifest, identity = compatibility_inputs
    if field == "dataset":
        states["b"]["dataset"]["config_sha256"] = "different"
    else:
        states["b"][field] = "different"
    with pytest.raises(ValueError):
        check_compatibility(states, architectures, manifest, identity)


def test_empty_collector_has_no_strata():
    collector = ComparisonCollector()
    assert collector.boards == [] and collector.strata() == {} and collector.surface_support() == {}


def test_evaluation_identity_must_match_manifest(compatibility_inputs):
    states, architectures, manifest, identity = compatibility_inputs
    identity = {**identity, "dataset_name": "other"}
    with pytest.raises(ValueError, match="Evaluation dataset identity"):
        check_compatibility(states, architectures, manifest, identity)


def test_comparison_marks_distinct_extraction_implementations(compatibility_inputs):
    checkpoints, architectures, manifest, identity = compatibility_inputs
    checkpoints['b']['extraction_implementation'] = 'torch-separable-v1'
    result = check_compatibility(checkpoints, architectures, manifest, identity)
    assert not result['controlled']
    assert 'extraction_implementation' in result['differences']['b']


def test_comparison_reports_patience_and_completed_training_budget(compatibility_inputs):
    checkpoints, architectures, manifest, identity = compatibility_inputs
    checkpoints['a']['config'].update(epochs=20, patience=3)
    checkpoints['b']['config'].update(epochs=20, patience=5)
    checkpoints['a']['completed_epochs'] = 7
    checkpoints['b']['completed_epochs'] = 9
    result = check_compatibility(checkpoints, architectures, manifest, identity)
    assert not result['controlled']
    assert {'patience', 'completed_epochs'} <= set(result['differences']['b'])


def test_scheduler_policy_comparison_and_legacy_defaults(compatibility_inputs):
    states, architectures, manifest, identity = compatibility_inputs
    states["b"]["config"].update(scheduler="none", cosine_t_max=50, cosine_eta_min=1e-5)
    assert check_compatibility(states, architectures, manifest, identity)["controlled"]
    states["b"]["config"].update(scheduler="cosine", cosine_t_max=2)
    result = check_compatibility(states, architectures, manifest, identity)
    assert {"scheduler", "cosine_t_max"} <= set(result["differences"]["b"])
