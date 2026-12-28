"""Contracts for the next cell dataset configuration and shared board policy."""
import json
from random import Random
from dataclasses import replace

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
    expected_board = shared.board.to_dict() | {"mine_density_range": (.05, .25), "use_standard_mine_counts": True}
    expected_board["target_pitch"] = True
    expected_board["min_target_pitch"] = 8
    expected_board["min_effective_cell_size"] = None
    assert policy.board.to_dict() == expected_board
    assert policy.gameplay == shared.gameplay
    for name in ("appearance", "desktop"):
        assert getattr(policy, name) == getattr(shared, name)
    assert policy.game_ui.game_zoom_weights == {1.: 1}
    assert policy.capture.resize_probability == 0
    assert policy.capture.jpeg_quality_weights == {None: 1}
    assert policy.capture.upsampling_weights == shared.capture.upsampling_weights
    assert policy.capture.downsampling_weights == shared.capture.downsampling_weights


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


def test_current_policy_roundtrip_and_fingerprint():
    for flag in (True, False):
        board = BoardPolicy(use_standard_mine_counts=flag)
        assert BoardPolicy.from_dict(json.loads(json.dumps(board.to_dict()))) == board
    policy = SamplingPolicy(board=BoardPolicy(use_standard_mine_counts=False, min_effective_cell_size=None),
                            gameplay=GameplayPolicy(question_mark_probability=0))
    snapshot = json.loads(json.dumps(policy.to_dict()))
    restored = SamplingPolicy.from_dict(snapshot)
    assert json.loads(json.dumps(restored.to_dict())) == snapshot
    assert canonical_fingerprint(restored.to_dict()) == canonical_fingerprint(snapshot)


def test_density_sampling_draw_and_bounds():
    policy = BoardPolicy(use_standard_mine_counts=False, mine_density_range=(.2, .4))
    actual_rng, expected_rng = Random(12), Random(12)
    expected = round(81 * expected_rng.uniform(.2, .4))
    assert sample_mine_count(actual_rng, rows=9, columns=9, branch="beginner", policy=policy) == expected
    assert actual_rng.getstate() == expected_rng.getstate()
    assert sample_mine_count(Random(1), rows=1, columns=2, branch="variable", policy=policy) == 1
    with pytest.raises(ValueError):
        sample_mine_count(Random(1), rows=9, columns=9, branch="unknown", policy=policy)


def test_shared_legibility_policy_default_and_roundtrip():
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
    from cell_recognition.dataset.schema import config_fingerprint

    config = GenerationConfig()
    assert config.sampling.legibility == LegibilityPolicy.extended()
    assert preset('smoke').sampling.legibility == LegibilityPolicy.extended()
    off = replace(config, sampling=replace(config.sampling, legibility=LegibilityPolicy(min_flag_size=None)))
    assert off.to_dict()['sampling']['legibility'] == {
        'min_flag_size': None, 'min_mine_size': (5, 5),
        'min_glyph_height': 5.
    }
    assert 'enforce_symbol_legibility' not in off.to_dict()
    assert GenerationConfig.from_dict(off.to_dict()).to_dict() == off.to_dict()
    assert config_fingerprint(config) != config_fingerprint(off)
    assert off.sampling.legibility == LegibilityPolicy(min_flag_size=None)


def test_generation_config_rejects_ordinary_resize_with_target_pitch():
    data = GenerationConfig().to_dict()
    data["sampling"]["capture"]["resize_probability"] = .5
    with pytest.raises(ValueError, match="disabled ordinary resizing"):
        GenerationConfig.from_dict(data)


@pytest.mark.parametrize("name", ["safe", "extended"])
def test_policy_resolution_and_split_eligibility(name):
    from synthetic_scenes.sampling.appearance.font import sample_font_face
    from synthetic_scenes.sampling.appearance.mine import sample_mine
    from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, pool_families
    from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
    from cell_recognition.dataset.constants import PRESETS
    from cell_recognition.dataset.schema import SavedGenerationConfig

    for size, counts in PRESETS.items():
        config = preset(size, policy=name)
        assert (config.train, config.val, config.test) == counts
        assert config.policy == name
        assert GenerationConfig.from_dict(config.to_dict()) == config
        SavedGenerationConfig(config.to_dict())
    sampling = config.sampling
    assert sampling.appearance == getattr(AppearancePolicy, name)()
    assert sampling.legibility == getattr(LegibilityPolicy, name)()
    assert sampling.board == getattr(BoardPolicy, name)(target_pitch=True, min_effective_cell_size=None)
    assert sampling.capture == default_sampling_policy().capture
    font = sampling.appearance.font
    for split, pool in zip(("train", "val", "test"), ("training", "validation", "test"), strict=True):
        for category, weight in font.font_category_weights.items():
            if weight:
                families = {family for group in FONT_POOL_ELIGIBILITY[pool]
                            for family in pool_families(group, category)}
                selected = replace(font, font_category_weights={category: 1})
                family, _ = sample_font_face(Random(42), split=split, policy=selected)
                assert family in families
    mine = sampling.appearance.mine
    assert bool(mine.mine_design_weights["asterisk"]) == (name == "extended")
    for design, weight in mine.mine_design_weights.items():
        if weight:
            selected = replace(mine, mine_design_weights={design: 1})
            assert sample_mine(Random(42), style="classic", mode="mixed", policy=selected)["mine_design"] == design


@pytest.mark.parametrize("name,other", [("safe", "extended"), ("extended", "safe")])
def test_named_policy_requires_matching_sampling(name, other):
    config = GenerationConfig(policy=name)
    assert config.sampling == default_sampling_policy(name)
    snapshot = json.loads(json.dumps(config.to_dict()))
    assert snapshot["policy"] == name
    assert GenerationConfig.from_dict(snapshot) == config
    assert GenerationConfig(policy=name, sampling=config.sampling) == config
    assert preset("smoke", policy=name, sampling=config.sampling).policy == name

    conflicting = default_sampling_policy(other)
    with pytest.raises(ValueError, match="does not match"):
        GenerationConfig(policy=name, sampling=conflicting)
    with pytest.raises(ValueError, match="does not match"):
        preset("smoke", policy=name, sampling=conflicting)
    with pytest.raises(ValueError, match="does not match"):
        GenerationConfig.from_dict({**snapshot, "sampling": conflicting.to_dict()})


def test_custom_sampling_is_unlabeled_unless_explicitly_named():
    assert preset("smoke").policy == "extended"
    safe = default_sampling_policy("safe")
    custom = replace(safe, board=replace(safe.board, board_size_weights={"beginner": 1}))
    for config in (GenerationConfig(sampling=custom), preset("smoke", sampling=custom)):
        assert config.policy is None
        snapshot = config.to_dict()
        assert "policy" not in snapshot
        assert snapshot["sampling"] == custom.to_dict()
        assert GenerationConfig.from_dict(snapshot) == config
    with pytest.raises(ValueError, match="does not match"):
        preset("smoke", policy="safe", sampling=custom)
    with pytest.raises(ValueError, match="Unknown sampling policy"):
        preset("smoke", policy="unknown", sampling=custom)


def test_saved_snapshot_is_independent_of_current_defaults(monkeypatch):
    from cell_recognition.dataset import generation_config
    from cell_recognition.dataset.schema import SavedGenerationConfig

    snapshot = GenerationConfig(policy="safe").to_dict()
    historical = {key: value for key, value in snapshot.items() if key != "policy"}
    changed = default_sampling_policy("extended")
    monkeypatch.setattr(generation_config, "default_sampling_policy", lambda policy: changed)
    for saved in (snapshot, historical):
        assert SavedGenerationConfig(saved).to_dict() == saved
