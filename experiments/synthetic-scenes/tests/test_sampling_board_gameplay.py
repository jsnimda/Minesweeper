"""Board and gameplay sampling contracts."""
from copy import deepcopy
import json
from random import Random

import pytest

from synthetic_scenes.sampling.constants.board import BOARD_DIMENSION_DISTRIBUTION, MINE_DENSITY_RANGE
from synthetic_scenes.sampling.board import sample_board, sample_board_count, sample_dimensions, sample_mine_count
from synthetic_scenes.sampling.gameplay import sample_gameplay
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy


def test_policy_json_roundtrip_and_copy():
    weights = {1: 1}
    board = BoardPolicy(board_count_weights=weights)
    weights[1] = 0
    assert BoardPolicy.from_dict(json.loads(json.dumps(board.to_dict()))) == board
    game = GameplayPolicy()
    assert GameplayPolicy.from_dict(json.loads(json.dumps(game.to_dict()))) == game


def test_board_limits_identity_and_reproducibility():
    policy = BoardPolicy(board_size_weights={"variable": 1}, portrait_probability=0)
    first = sample_board(Random(4), board_count=4, policy=policy, min_dimension=9, max_dimension=20)
    assert first == sample_board(Random(4), board_count=4, policy=policy, min_dimension=9, max_dimension=20)
    assert first["branch"] == "variable" and 9 <= first["rows"] <= first["columns"] <= 20
    assert 0 < first["mine_count"] < first["rows"] * first["columns"]
    assert 10 <= first["cell_size"] <= 64
    with pytest.raises(ValueError):
        sample_dimensions(Random(1), board_count=4, policy=policy, min_dimension=31)
    assert sample_mine_count(Random(1), rows=9, columns=9, branch="beginner", policy=policy) == 10


def test_standard_and_constrained_selection():
    policy = BoardPolicy(board_size_weights={"beginner": 1, "expert": 1})
    result = sample_board(Random(1), board_count=1, policy=policy, max_dimension=10)
    assert (result["branch"], result["rows"], result["columns"], result["mine_count"]) == ("beginner", 9, 9, 10)
    assert sample_board_count(Random(1), policy=BoardPolicy(board_count_weights={0: 1})) == 0


@pytest.mark.parametrize("category,status", [("hidden", "new"), ("very_early", "active"), ("early", "active"), ("mid", "active"), ("late", "active"), ("finished", "won")])
def test_gameplay_categories(category, status):
    policy = GameplayPolicy(progress_category_weights={category: 1}, finished_status_weights={"won": 1})
    result = sample_gameplay(Random(7), policy=policy)
    assert result == sample_gameplay(Random(7), policy=policy)
    assert result["status"] == status
    assert result["elapsed_seconds"] == 0 if status == "new" else result["elapsed_seconds"] >= 1
    assert result["progress"] == 1 if status == "won" else result["progress"] < 1


def test_invalid_policies():
    with pytest.raises(ValueError):
        BoardPolicy(aspect_ratio_weights={(0.5, 1.0): 1})
    with pytest.raises(ValueError):
        GameplayPolicy(progress_ranges={"early": (0, 1), "mid": (0, 1), "late": (0, 1)})


def test_lost_game_and_density_override():
    game = GameplayPolicy(progress_category_weights={"finished": 1}, finished_status_weights={"lost": 1}, lost_progress_range=(0.4, 0.4), elapsed_seconds_range=(12, 12), question_mark_probability=0)
    assert sample_gameplay(Random(3), policy=game) == {"category": "finished", "status": "lost", "progress": 0.4, "elapsed_seconds": 12, "generation_mode": "normal"}
    board = BoardPolicy(mine_density_range=(0.2, 0.2))
    assert sample_mine_count(Random(3), rows=10, columns=10, branch="variable", policy=board) == 20


def test_variable_dimensions_exclude_one_cell_boards():
    policy = BoardPolicy(
        min_board_dimension=1,
        resolution_caps={"tiny": 64},
        board_dimension_distribution={"tiny": {"weight": 1, "range": (1, 2)}},
        board_size_weights={"variable": 1},
        aspect_ratio_weights={(1.0, 2.0): 1},
    )
    with pytest.raises(ValueError, match="dimensions"):
        sample_dimensions(Random(0), board_count=1, policy=policy, max_dimension=1)
    outcomes = set()
    for seed in range(100):
        result = sample_dimensions(Random(seed), board_count=1, policy=policy, max_dimension=2)
        rows, columns = result["rows"], result["columns"]
        assert 1 <= rows <= 2 and 1 <= columns <= 2 and rows * columns >= 2
        assert 0 < sample_mine_count(Random(seed), rows=rows, columns=columns,
                                     branch="variable", policy=policy) < rows * columns
        outcomes.add((rows, columns))
    assert (1, 2) in outcomes or (2, 1) in outcomes
    assert (2, 2) in outcomes


@pytest.mark.parametrize("mode", ["normal", "balanced"])
def test_gameplay_mode_roundtrip(mode):
    policy = GameplayPolicy(generation_mode=mode)
    assert GameplayPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    assert policy.to_dict()["generation_mode"] == mode


@pytest.mark.parametrize("mode", ["targeted", "other", None, 1, []])
def test_invalid_gameplay_generation_mode(mode):
    with pytest.raises(ValueError, match="generation_mode"):
        GameplayPolicy(generation_mode=mode)


def test_balanced_generation_does_not_sample_markers():
    normal_rng, balanced_rng = Random(29), Random(29)
    settings = {"progress_category_weights": {"mid": 1}, "question_mark_probability": 1}
    normal = sample_gameplay(normal_rng, policy=GameplayPolicy(**settings))
    balanced = sample_gameplay(balanced_rng, policy=GameplayPolicy(generation_mode="balanced", **settings))
    assert normal.pop("generation_mode") == "normal"
    assert balanced.pop("generation_mode") == "balanced"
    assert normal.pop("question_mark_limit") in (1, 2, 3)
    assert normal == balanced
    assert normal_rng.getstate() != balanced_rng.getstate()


def test_gameplay_defaults_and_disabled_question_marks():
    policy = GameplayPolicy(question_mark_probability=0)
    assert policy.progress_category_weights == {"hidden": 15, "very_early": 15, "early": 20, "mid": 25, "late": 15, "finished": 10}
    assert policy.lost_progress_range == (0.05, 0.95)
    snapshot = json.loads(json.dumps(policy.to_dict()))
    assert GameplayPolicy.from_dict(snapshot) == policy
    assert GameplayPolicy.from_dict(snapshot).question_mark_probability == 0


@pytest.mark.parametrize("field", ["generation_mode", "question_mark_probability", "question_mark_count_range"])
def test_saved_gameplay_requires_current_fields(field):
    snapshot = GameplayPolicy().to_dict()
    del snapshot[field]
    before = deepcopy(snapshot)
    with pytest.raises(ValueError, match=field):
        GameplayPolicy.from_dict(snapshot)
    assert snapshot == before


@pytest.mark.parametrize("value", [-0.1, 1.1, float("nan"), float("inf"), True, "0.5"])
def test_invalid_marker_probability(value):
    with pytest.raises(ValueError, match="question_mark_probability"):
        GameplayPolicy(question_mark_probability=value)


@pytest.mark.parametrize("value", [(0, 1), (2, 1), (1, 2.0), (True, 2), (1,), "1,3"])
def test_invalid_marker_count_range(value):
    with pytest.raises(ValueError, match="question_mark_count_range"):
        GameplayPolicy(question_mark_count_range=value)


@pytest.mark.parametrize("category,finished,status", [
    ("hidden", "won", "new"), ("mid", "won", "active"),
    ("finished", "won", "won"), ("finished", "lost", "lost"),
])
@pytest.mark.parametrize("probability", [0, 1])
def test_marker_sampling_by_status(category, finished, status, probability):
    policy = GameplayPolicy(progress_category_weights={category: 1}, finished_status_weights={finished: 1},
                            question_mark_probability=probability, question_mark_count_range=(3, 3))
    result = sample_gameplay(Random(10), policy=policy)
    assert result == sample_gameplay(Random(10), policy=policy)
    assert result["status"] == status
    assert result.get("question_mark_limit", 0) == (3 if probability and status in ("active", "lost") else 0)


def test_balanced_marker_settings_do_not_change_random_state():
    settings = {"generation_mode": "balanced", "progress_category_weights": {"mid": 1}}
    a, b = Random(7), Random(7)
    assert sample_gameplay(a, policy=GameplayPolicy(**settings, question_mark_probability=0)) == sample_gameplay(
        b, policy=GameplayPolicy(**settings, question_mark_probability=1, question_mark_count_range=(5, 5)))
    assert a.getstate() == b.getstate()


def test_default_dimension_distribution_and_density():
    assert BOARD_DIMENSION_DISTRIBUTION == {
        "small": {
            "weight": 35,
            "range": (5, 19),
        },
        "normal": {
            "weight": 35,
            "range": (20, 39),
        },
        "large": {
            "weight": 15,
            "range": (40, 69),
        },
        "extra_large": {
            "weight": 15,
            "range": (70, 100),
        },
    }
    assert BoardPolicy().mine_density_range == MINE_DENSITY_RANGE == (0.05, 0.25)
    for branch, rows, columns, mines in (
        ("beginner", 9, 9, 10),
        ("intermediate", 16, 16, 40),
        ("expert", 16, 30, 99),
    ):
        assert sample_mine_count(Random(7), rows=rows, columns=columns, branch=branch, policy=BoardPolicy()) == mines


@pytest.mark.parametrize("bounds", [(5, 19), (20, 39), (40, 69), (70, 100), (101, 120)])
def test_custom_dimension_ranges_and_limits(bounds):
    policy = BoardPolicy(
        board_size_weights={"variable": 1},
        resolution_caps={"chosen": 24},
        board_dimension_distribution={"chosen": {"weight": 1, "range": bounds}},
        aspect_ratio_weights={(1.0, 1.0): 1},
        max_board_dimension_by_count={1: 120, 2: 60, 3: 40, 4: 30},
    )
    for seed in range(10):
        result = sample_dimensions(Random(seed), board_count=1, policy=policy)
        assert bounds[0] <= result["rows"] == result["columns"] <= bounds[1]
    if bounds[0] <= 30:
        result = sample_dimensions(Random(9), board_count=4, policy=policy)
        assert max(result["rows"], result["columns"]) <= 30
    else:
        with pytest.raises(ValueError, match="outcome"):
            sample_dimensions(Random(9), board_count=4, policy=policy)


@pytest.mark.parametrize("board_count,limit", [(1, 100), (2, 60), (3, 40), (4, 30)])
def test_variable_dimensions_respect_each_board_count_limit(board_count, limit):
    policy = BoardPolicy(board_size_weights={"variable": 1})
    for seed in range(20):
        result = sample_dimensions(Random(seed), board_count=board_count, policy=policy)
        assert 5 <= min(result["rows"], result["columns"]) <= max(result["rows"], result["columns"]) <= limit


def test_truncated_category_weights_and_aspect_feasibility(monkeypatch):
    from synthetic_scenes.sampling import board as sampler

    calls = []
    def choose_first(rng, weights):
        calls.append(dict(weights))
        return next(iter(weights))
    monkeypatch.setattr(sampler, "choose", choose_first)
    policy = BoardPolicy(
        board_size_weights={"variable": 1},
        aspect_ratio_weights={(1.0, 1.0): 1, (3.0, 4.0): 1},
        portrait_probability=0,
    )
    result = sample_dimensions(Random(3), board_count=1, policy=policy, min_dimension=10, max_dimension=25)
    assert calls[1] == {(1.0, 1.0): 1}
    assert calls[2] == pytest.approx({"small": 35 * 10 / 15, "normal": 35 * 6 / 20})
    assert 10 <= result["rows"] <= result["columns"] <= 25


def test_restricted_dimension_support_and_no_outcome():
    policy = BoardPolicy(
        board_size_weights={"variable": 1, "beginner": 1},
        resolution_caps={"short": 64, "disabled": 48},
        board_dimension_distribution={
            "short": {
                "weight": 1,
                "range": (5, 6),
            },
            "disabled": {
                "weight": 0,
                "range": (20, 30),
            },
        },
        aspect_ratio_weights={(2.0, 3.0): 1},
    )
    result = sample_dimensions(Random(1), board_count=1, policy=policy)
    assert (result["branch"], result["rows"], result["columns"]) == ("beginner", 9, 9)
    variable = BoardPolicy(
        board_size_weights={"variable": 1},
        resolution_caps={"short": 64, "disabled": 48},
        board_dimension_distribution={
            "short": {
                "weight": 1,
                "range": (5, 6),
            },
            "disabled": {
                "weight": 0,
                "range": (20, 30),
            },
        },
        aspect_ratio_weights={(2.0, 3.0): 1},
    )
    with pytest.raises(ValueError, match="outcome"):
        sample_dimensions(Random(1), board_count=1, policy=variable)


@pytest.mark.parametrize("distribution", [
    {},
    {"bad": {"weight": 0, "range": (5, 6)}},
    {"bad": {"weight": -1, "range": (5, 6)}},
    {"bad": {"weight": float("nan"), "range": (5, 6)}},
    {"bad": {"weight": 1, "range": (0, 6)}},
    {"bad": {"weight": 1, "range": (6, 5)}},
    {"bad": {"weight": 1, "range": (5, 6.0)}},
    {"bad": {"weight": 1}},
    {1: {"weight": 1, "range": (5, 6)}},
    {"a": {"weight": 1, "range": (5, 8)}, "b": {"weight": 0, "range": (8, 10)}},
])
def test_invalid_dimension_distribution(distribution):
    with pytest.raises(ValueError):
        BoardPolicy(board_dimension_distribution=distribution)


def test_dimension_policy_copy_json_and_incomplete_snapshot():
    distribution = {"custom": {"weight": 1, "range": [3, 12]}}
    board = BoardPolicy(board_dimension_distribution=distribution, resolution_caps={"custom": 64})
    distribution["custom"]["range"][0] = 7
    assert board.board_dimension_distribution["custom"]["range"] == (3, 12)
    assert BoardPolicy.from_dict(json.loads(json.dumps(board.to_dict()))) == board
    from synthetic_scenes.sampling.policy import SamplingPolicy
    policy = SamplingPolicy(board=board)
    assert SamplingPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    old = policy.to_dict()
    del old["board"]["board_dimension_distribution"]
    with pytest.raises(ValueError, match="board_dimension_distribution"):
        SamplingPolicy.from_dict(old)


def test_very_early_range_and_historical_policy():
    policy = GameplayPolicy(progress_category_weights={"very_early": 1})
    assert all(0.001 <= sample_gameplay(Random(seed), policy=policy)["progress"] <= 0.05
               for seed in range(100))
    saved = GameplayPolicy().to_dict()
    saved["progress_category_weights"] = {"hidden": 15, "early": 25, "mid": 30, "late": 20, "finished": 10}
    del saved["progress_ranges"]["very_early"]
    assert GameplayPolicy.from_dict(saved).to_dict() == saved
    saved["progress_category_weights"]["very_early"] = 1
    with pytest.raises(ValueError, match="progress ranges"):
        GameplayPolicy.from_dict(saved)


@pytest.mark.parametrize("branch,rows,columns,mines", [
    ("beginner", 9, 9, 10), ("intermediate", 16, 16, 40), ("expert", 16, 30, 99),
])
def test_standard_mine_counts_with_new_density(branch, rows, columns, mines):
    assert sample_mine_count(Random(2), rows=rows, columns=columns, branch=branch, policy=BoardPolicy()) == mines
