"""Scene composition and policy serialization contracts."""
from copy import deepcopy
import json
from random import Random

import pytest

from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.scene import sample_game_content, sample_scene
from synthetic_scenes.schema import GameContent, SceneSpec


def configured(count=1):
    return SamplingPolicy(appearance={"style": {"appearance_mode_weights": {"default": 1}}},
                          board={"board_count_weights": {count: 1}, "board_size_weights": {"variable": 1}},
                          gameplay={"progress_category_weights": {"hidden": 1}},
                          game_ui={"game_zoom_weights": {1.25: 1}},
                          desktop={"cleanliness_weights": {"minimal": 1}})


def test_policy_roundtrip_and_defensive_copy():
    original = configured(2)
    policy = SamplingPolicy(board=original.board, appearance=original.appearance)
    before = deepcopy(policy)
    original.board.board_count_weights[2] = 0
    assert policy == before
    restored = SamplingPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    assert sample_scene(Random(4), mode="desktop", policy=policy, split="train", faces=None) == sample_scene(Random(4), mode="desktop", policy=restored, split="train", faces=None)


@pytest.mark.parametrize("mode", ["desktop", "game", "grid"])
def test_scene_modes_schema_and_metadata(mode):
    policy = configured(2)
    result = sample_scene(Random(12), mode=mode, policy=policy, split="test", faces=None,
                          min_dimension=8, max_dimension=20)
    SceneSpec.model_validate(result["scene"])
    games = [window["content"] for window in result["scene"]["windows"] if window["type"] == "minesweeper"]
    assert len(games) == (2 if mode == "desktop" else 1)
    assert all(8 <= game["rows"] <= 20 and 8 <= game["columns"] <= 20 for game in games)
    assert all(game["appearance"]["zoom"] == 1.25 for game in games)
    assert len(result["metadata"]["games"]) == len(games)
    json.dumps(result["metadata"])
    if mode != "desktop":
        assert "desktop" not in result["scene"] and "board_count" not in result["metadata"]


def test_zero_board_desktop_and_content():
    result = sample_scene(Random(3), mode="desktop", policy=configured(0), split="val", faces=None)
    assert result["metadata"]["board_count"] == 0
    assert result["scene"]["windows"] == []
    SceneSpec.model_validate(result["scene"])
    game = sample_game_content(Random(3), policy=configured(), board_count=1, split="val", faces=None)
    GameContent.model_validate(game["content"])


def test_sampled_marker_limit_propagates_to_scene_content():
    base = configured()
    policy = SamplingPolicy(board=base.board, appearance=base.appearance, game_ui=base.game_ui,
                            gameplay={"progress_category_weights": {"mid": 1},
                                      "question_mark_probability": 1, "question_mark_count_range": (3, 3)})
    result = sample_game_content(Random(3), policy=policy, board_count=1, split="val", faces=None)
    assert result["content"]["question_mark_limit"] == 3
    assert GameContent.model_validate(result["content"]).question_mark_limit == 3


def test_capture_extent_and_infeasible_dimensions():
    with pytest.raises(ValueError, match="resize"):
        sample_scene(Random(3), mode="game", policy=configured(), split="train", faces=None, extent=True)
    with pytest.raises(ValueError, match="dimensions"):
        sample_scene(Random(3), mode="grid", policy=configured(), split="train", faces=None, min_dimension=101)
    policy = SamplingPolicy(appearance={"style": {"appearance_mode_weights": {"default": 1}}},
                            capture={"resize_range": (1, 1), "resampling_weights": {"BILINEAR": 1}})
    result = sample_scene(Random(3), mode="game", policy=policy, split="train", faces=None, extent=True)
    assert result["metadata"]["capture"]["resampling"] == "BILINEAR"


def test_invalid_extent_is_rejected_before_rng_and_appearance(monkeypatch):
    def unexpected_appearance(*args, **kwargs):
        pytest.fail("appearance sampling ran before extent validation")

    monkeypatch.setattr("synthetic_scenes.sampling.scene.sample_appearance", unexpected_appearance)
    rng = Random(42)
    before = rng.getstate()
    with pytest.raises(ValueError, match="resize"):
        sample_scene(rng, mode="game", policy=configured(), split="train", faces=None, extent=True)
    assert rng.getstate() == before

    policy = SamplingPolicy(capture={"resize_range": (1, 1), "resampling_weights": {"LANCZOS": 1}})
    with pytest.raises(ValueError, match="resampling"):
        sample_scene(rng, mode="game", policy=policy, split="train", faces=None, extent=True)
    assert rng.getstate() == before


def test_complete_policy_roundtrip_preserves_saved_snapshot():
    snapshot = json.loads(json.dumps(configured().to_dict()))
    before = deepcopy(snapshot)
    restored = SamplingPolicy.from_dict(snapshot)
    assert json.loads(json.dumps(restored.to_dict())) == before
    assert snapshot == before


@pytest.mark.parametrize("domain,field", [
    ("board", "min_effective_cell_size"), ("board", "use_standard_mine_counts"),
    ("board", "board_dimension_distribution"), ("gameplay", "generation_mode"),
    ("gameplay", "question_mark_probability"), ("gameplay", "question_mark_count_range"),
    ("capture", "resize_probability"),
])
def test_saved_policy_requires_current_fields(domain, field):
    snapshot = json.loads(json.dumps(configured().to_dict()))
    del snapshot[domain][field]
    before = deepcopy(snapshot)
    with pytest.raises(ValueError, match=field):
        SamplingPolicy.from_dict(snapshot)
    assert snapshot == before


def test_partial_mapping_construction_keeps_current_defaults():
    policy = SamplingPolicy(board={"use_standard_mine_counts": False},
                            gameplay={"question_mark_probability": 0},
                            capture={"resize_probability": 0})
    assert policy.board.use_standard_mine_counts is False
    assert policy.board.min_effective_cell_size == SamplingPolicy().board.min_effective_cell_size
    assert policy.gameplay.generation_mode == "normal"
    assert policy.gameplay.question_mark_probability == 0
    assert policy.capture.resize_probability == 0


@pytest.mark.parametrize("mode", ["game", "grid", "desktop"])
def test_generation_mode_propagates_without_random_draws(mode):
    normal = configured()
    balanced = SamplingPolicy(appearance=normal.appearance, board=normal.board,
                              gameplay={"progress_category_weights": {"hidden": 1},
                                        "generation_mode": "balanced"},
                              game_ui=normal.game_ui, desktop=normal.desktop,
                              capture=normal.capture)
    normal_rng, balanced_rng = Random(14), Random(14)
    a = sample_scene(normal_rng, mode=mode, policy=normal, split="train", faces=None)
    b = sample_scene(balanced_rng, mode=mode, policy=balanced, split="train", faces=None)
    assert normal_rng.getstate() == balanced_rng.getstate()
    for result, expected in ((a, "normal"), (b, "balanced")):
        assert result["scene"]["windows"][0]["content"]["generation_mode"] == expected
        assert result["metadata"]["games"][0]["generation_mode"] == expected
        SceneSpec.model_validate(result["scene"])
    a["scene"]["windows"][0]["content"].pop("generation_mode")
    b["scene"]["windows"][0]["content"].pop("generation_mode")
    a["metadata"]["games"][0].pop("generation_mode")
    b["metadata"]["games"][0].pop("generation_mode")
    assert a == b


def test_historical_generation_policy_is_not_silently_replayed():
    snapshot = SamplingPolicy().to_dict()
    legacy = deepcopy(snapshot)
    legacy["appearance"]["flag"]["independent_flag_probability"] = 0.5
    with pytest.raises((TypeError, ValueError)):
        SamplingPolicy.from_dict(legacy)
    legacy = deepcopy(snapshot)
    legacy["desktop"]["display_scale_weights_by_resolution"] = legacy["desktop"].pop(
        "display_scale_weights_by_category"
    )
    with pytest.raises((KeyError, TypeError, ValueError)):
        SamplingPolicy.from_dict(legacy)
