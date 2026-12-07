import json
from dataclasses import replace

import pytest

from legacy_fixtures import historical_config

from cell_recognition.dataset.sampling_config import (
    LegacySamplingConfig, SamplingConfig, SourceLimits, StrongPaletteConfig,
)
from cell_recognition.dataset.schema import config_fingerprint


def test_historical_config_serialization_and_fingerprint(historical_config):
    data = json.loads(json.dumps(historical_config.to_dict(), sort_keys=True))
    restored = SamplingConfig.from_dict(data)
    assert config_fingerprint(restored) == config_fingerprint(historical_config)
    assert config_fingerprint(replace(restored, seed=43)) != config_fingerprint(restored)
    data.pop("seed")
    with pytest.raises(ValueError, match="complete schema"):
        SamplingConfig.from_dict(data)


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
    ({"appearance": {"board_style_weights": {"unknown": 1}, "overrides": {}}}, "stored appearance"),
    ({"appearance": {"board_style_weights": {"classic": -1}, "overrides": {}}}, "stored appearance"),
    ({"dimensions": LegacySamplingConfig().dimensions | {"random_small": ((12, 5), (5, 12))}}, "ordered pair"),
    ({"dimensions": LegacySamplingConfig().dimensions | {"beginner": ((8, 9), (9, 9))}}, "fixed"),
    ({"active_progress_ranges": dict(early=(.01, .21), middle=(.20, .60), late=(.60, .95))}, "disjoint"),
    ({"lost_progress_range": (1.0, .2)}, "increasing"),
    ({"appearance": {}}, "stored appearance"),
    ({"targeted_fraction": .96}, "non-new"),
    ({"target_weights": {"wrong_flag": 1}}, "supported targeted"),
    ({"question_mark_probability": {"active": .1, "lost": .1, "won": .1}}, "active and lost"),
    ({"question_mark_probability": {"active": 1.1, "lost": 0}}, "active and lost"),
    ({"question_mark_count_range": (0, 3)}, "positive integers"),
])
def test_invalid_sampling_policies_are_rejected(historical_config, overrides, message):
    with pytest.raises(ValueError, match=message):
        replace(historical_config, **overrides)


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
    config = LegacySamplingConfig(appearance_weights=dict(faithful=.5, moderate=.5, strong=0))
    snapshot = config.to_dict()
    assert LegacySamplingConfig.from_dict(snapshot) == config
    snapshot.pop("strong_palette")
    legacy = LegacySamplingConfig.from_dict(snapshot)
    assert legacy.strong_palette is None and legacy.to_dict() == snapshot
    with pytest.raises(ValueError, match="requires StrongPaletteConfig"):
        LegacySamplingConfig.from_dict(snapshot | {"appearance_weights": LegacySamplingConfig().appearance_weights})
