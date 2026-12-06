"""Contracts for the next cell dataset configuration and shared board policy."""
import json
from random import Random

import pytest

from cell_recognition.dataset.generation_config import GenerationConfig, default_sampling_policy, preset
from synthetic_scenes.provenance import canonical_fingerprint
from synthetic_scenes.sampling.board import sample_mine_count
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policies.gameplay import GameplayPolicy


def test_default_policy_overrides_only_requested_settings():
    policy = default_sampling_policy()
    shared = SamplingPolicy()
    expected_board = shared.board.to_dict() | {"mine_density_range": (.2, .4), "use_standard_mine_counts": False}
    assert policy.board.to_dict() == expected_board
    expected_game = shared.gameplay.to_dict() | {
        "generation_mode": "balanced",
        "progress_category_weights": {"hidden": 0, "early": 0, "mid": 50, "late": 0, "finished": 50},
        "progress_ranges": shared.gameplay.progress_ranges | {"mid": (.1, .9)},
        "finished_status_weights": {"won": 40, "lost": 60},
        "lost_progress_range": (.1, .9),
    }
    assert policy.gameplay.to_dict() == expected_game
    for name in ("appearance", "game_ui", "desktop", "capture"):
        assert getattr(policy, name) == getattr(shared, name)


@pytest.mark.parametrize("name,counts,seed", [
    ("smoke", (40, 12, 12), 42),
    ("development", (4000, 500, 500), 43),
    ("extended", (20000, 2500, 2500), 45),
    ("evaluation_only", (0, 0, 1000), 44),
])
def test_presets(name, counts, seed):
    config = preset(name, seed=7)
    assert (config.train, config.val, config.test, config.seed) == (*counts, 7)
    assert preset(name).seed == seed
    assert preset(name, seed=None).seed == seed


def test_generation_roundtrip_and_detached_values():
    config = GenerationConfig()
    assert config.standalone_source_budget == {"max_dimension": 4096, "max_pixels": 12_000_000}
    snapshot = json.loads(json.dumps(config.to_dict()))
    restored = GenerationConfig.from_dict(snapshot)
    assert restored.to_dict() == config.to_dict()
    assert canonical_fingerprint(restored.to_dict()) == canonical_fingerprint(snapshot)
    snapshot["standalone_source_budget"]["max_pixels"] = 1
    assert restored.standalone_source_budget["max_pixels"] == 12_000_000
    with pytest.raises(ValueError):
        preset("unknown")


@pytest.mark.parametrize("kwargs", [
    {"train": -1}, {"seed": True}, {"workers": 0}, {"max_attempts": 0},
    {"png_compression": 10}, {"progress": 1}, {"sampling": {}},
    {"standalone_source_budget": {"max_dimension": 1}},
    {"standalone_source_budget": {"max_dimension": True, "max_pixels": 1}},
])
def test_invalid_generation_config(kwargs):
    with pytest.raises(ValueError):
        GenerationConfig(**kwargs)


@pytest.mark.parametrize("value", [1, 0, None, "true"])
def test_standard_mine_count_flag_validation(value):
    with pytest.raises(ValueError, match="use_standard_mine_counts"):
        BoardPolicy(use_standard_mine_counts=value)


@pytest.mark.parametrize("branch,rows,columns,conventional", [
    ("beginner", 9, 9, 10), ("intermediate", 16, 16, 40), ("expert", 16, 30, 99),
])
def test_standard_mine_counts_and_random_draws(branch, rows, columns, conventional):
    default_rng, untouched_rng = Random(42), Random(42)
    assert sample_mine_count(default_rng, rows=rows, columns=columns, branch=branch, policy=BoardPolicy()) == conventional
    assert default_rng.getstate() == untouched_rng.getstate()
    policy = BoardPolicy(use_standard_mine_counts=False, mine_density_range=(.2, .2))
    assert sample_mine_count(Random(42), rows=rows, columns=columns, branch=branch, policy=policy) == round(rows * columns * .2)
    with pytest.raises(ValueError):
        sample_mine_count(Random(42), rows=rows + 1, columns=columns, branch=branch, policy=policy)


def test_policy_historical_shape_and_fingerprint():
    old = SamplingPolicy().to_dict()
    del old["board"]["use_standard_mine_counts"]
    del old["gameplay"]["generation_mode"]
    snapshot = json.loads(json.dumps(old))
    restored = SamplingPolicy.from_dict(snapshot)
    assert restored.board.use_standard_mine_counts is True
    assert restored.gameplay.generation_mode == "normal"
    assert json.loads(json.dumps(restored.to_dict())) == snapshot
    assert canonical_fingerprint(restored.to_dict()) == canonical_fingerprint(snapshot)
    for flag in (True, False):
        board = BoardPolicy(use_standard_mine_counts=flag)
        assert BoardPolicy.from_dict(json.loads(json.dumps(board.to_dict()))) == board
    gameplay = GameplayPolicy.from_dict(snapshot["gameplay"]).to_dict()
    assert json.loads(json.dumps(gameplay)) == snapshot["gameplay"]


def test_density_sampling_draw_and_bounds():
    policy = BoardPolicy(use_standard_mine_counts=False, mine_density_range=(.2, .4))
    actual_rng, expected_rng = Random(12), Random(12)
    expected = round(81 * expected_rng.uniform(.2, .4))
    assert sample_mine_count(actual_rng, rows=9, columns=9, branch="beginner", policy=policy) == expected
    assert actual_rng.getstate() == expected_rng.getstate()
    assert sample_mine_count(Random(1), rows=1, columns=2, branch="variable", policy=policy) == 1
    with pytest.raises(ValueError):
        sample_mine_count(Random(1), rows=9, columns=9, branch="unknown", policy=policy)
