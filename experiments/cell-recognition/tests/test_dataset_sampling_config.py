import json

import pytest

from cell_recognition.dataset.sampling_config import (
    SamplingConfig, SourceLimits, StrongPaletteConfig, preset,
)
from cell_recognition.dataset.schema import config_fingerprint


def test_default_sampling_policy():
    config = SamplingConfig()
    assert config.seed == 42
    assert config.board_weights == dict(
        beginner=.20, intermediate=.20, expert=.20, random_small=.15,
        random_medium=.20, random_large=.05,
    )
    assert list(config.dimensions.values()) == [
        ((9, 9), (9, 9)), ((16, 16), (16, 16)), ((16, 16), (30, 30)),
        ((5, 12), (5, 12)), ((13, 24), (13, 24)), ((25, 60), (25, 60)),
    ]
    assert config.pitch_bins == (
        (6, 11, .10), (12, 19, .20), (20, 31, .30),
        (32, 47, .20), (48, 64, .15), (65, 128, .05),
    )
    assert config.status_weights == dict(new=.05, active=.60, won=.10, lost=.25)
    assert config.active_progress_ranges == dict(
        early=(.01, .20), middle=(.20, .60), late=(.60, .95),
    )
    assert set(config.active_progress_weights.values()) == {1 / 3}
    assert config.style_weights == dict(classic=.25, windows7=.25, microsoft=.25, google=.25)
    assert config.appearance_weights == dict(faithful=.50, moderate=.30, strong=.20)
    assert config.strong_palette.relationship_weights == dict(
        covered_darker=.40, covered_brighter=.40, similar_chromatic=.20,
    )
    assert config.strong_palette.digit_mode_weights == dict(monochrome=.50, multicolor=.50)
    assert config.targeted_fraction == .20
    assert config.target_weights == dict.fromkeys(("number_5", "number_6", "number_7", "number_8"), .25)
    assert config.question_mark_probability == dict(active=.15, lost=.10)
    assert config.question_mark_count_range == (1, 3)


@pytest.mark.parametrize("name, counts", [
    ("smoke", (40, 12, 12)), ("development", (4000, 500, 500)),
    ("extended", (20000, 2500, 2500)),
])
def test_presets_use_the_same_policy(name, counts):
    config = preset(name, seed=7)
    assert config.seed == 7
    assert (config.train, config.val, config.test) == counts
    assert config.to_dict() == SamplingConfig(train=counts[0], val=counts[1], test=counts[2], seed=7).to_dict()


def test_config_serialization_and_fingerprint():
    config = preset("development")
    data = json.loads(json.dumps(config.to_dict(), sort_keys=True))
    restored = SamplingConfig.from_dict(data)
    assert config_fingerprint(restored) == config_fingerprint(config)
    assert config_fingerprint(preset("development", seed=43)) != config_fingerprint(config)
    data.pop("seed")
    with pytest.raises(ValueError, match="complete schema"):
        SamplingConfig.from_dict(data)
    with pytest.raises(ValueError, match="unknown dataset preset"):
        preset("unknown")


@pytest.mark.parametrize("overrides, message", [
    ({"train": -1}, "split counts"),
    ({"val": True}, "split counts"),
    ({"train": 0, "val": 0, "test": 0}, "split counts"),
    ({"seed": -1}, "seed"),
    ({"seed": "42"}, "seed"),
    ({"max_attempts_per_sample": 0}, "max_attempts"),
    ({"pitch_bins": ((6, 11, .8),)}, "sum to one"),
    ({"pitch_bins": ((6, 11, .5), (11, 19, .5))}, "disjoint"),
    ({"pitch_bins": ((8, 6, 1),)}, "ordered pair"),
    ({"pitch_bins": ((6, 11, float("nan")),)}, "probabilities"),
    ({"style_weights": {"classic": 1}}, "exactly"),
    ({"style_weights": dict(classic=1.1, windows7=-.1, microsoft=0, google=0)}, "probabilities"),
    ({"dimensions": SamplingConfig().dimensions | {"random_small": ((12, 5), (5, 12))}}, "ordered pair"),
    ({"dimensions": SamplingConfig().dimensions | {"beginner": ((8, 9), (9, 9))}}, "fixed"),
    ({"active_progress_ranges": dict(early=(.01, .21), middle=(.20, .60), late=(.60, .95))}, "disjoint"),
    ({"lost_progress_range": (1.0, .2)}, "increasing"),
    ({"strong_palette": None}, "requires StrongPaletteConfig"),
    ({"appearance_weights": dict(faithful=.5, moderate=.3, strong=.4)}, "sum to one"),
    ({"targeted_fraction": .96}, "non-new"),
    ({"target_weights": {"wrong_flag": 1}}, "supported targeted"),
    ({"question_mark_probability": {"active": .1, "lost": .1, "won": .1}}, "active and lost"),
    ({"question_mark_probability": {"active": 1.1, "lost": 0}}, "active and lost"),
    ({"question_mark_count_range": (0, 3)}, "positive integers"),
])
def test_invalid_sampling_policies_are_rejected(overrides, message):
    with pytest.raises(ValueError, match=message):
        SamplingConfig(**overrides)


@pytest.mark.parametrize("limits", [
    {"max_width": 0}, {"max_height": -1}, {"max_pixels": True}, {"max_pixels": 2.0},
])
def test_invalid_source_limits(limits):
    with pytest.raises(ValueError, match="positive integers"):
        SourceLimits(**limits)


def test_source_limits_check_each_axis_and_area():
    limits = SourceLimits()
    assert limits.allows(4096, 2929)
    assert not limits.allows(4096, 2930)
    assert not limits.allows(4097, 100)
    assert not limits.allows(100, 4097)


@pytest.mark.parametrize("options", [
    {"relationship_weights": dict(covered_darker=.5, covered_brighter=.5)},
    {"relationship_weights": dict(covered_darker=.6, covered_brighter=.4, similar_chromatic=.2)},
    {"digit_mode_weights": dict(monochrome=.4, multicolor=.4)},
    {"max_candidates": 0},
])
def test_invalid_strong_palette_policy(options):
    with pytest.raises(ValueError):
        StrongPaletteConfig(**options)


def test_zero_strong_supports_legacy_and_explicit_current_snapshots():
    config = SamplingConfig(appearance_weights=dict(faithful=.5, moderate=.5, strong=0))
    snapshot = config.to_dict()
    assert SamplingConfig.from_dict(snapshot) == config
    snapshot.pop("strong_palette")
    legacy = SamplingConfig.from_dict(snapshot)
    assert legacy.strong_palette is None and legacy.to_dict() == snapshot
    with pytest.raises(ValueError, match="requires StrongPaletteConfig"):
        SamplingConfig.from_dict(snapshot | {"appearance_weights": SamplingConfig().appearance_weights})
