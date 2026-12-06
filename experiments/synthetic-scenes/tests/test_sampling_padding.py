"""Region padding policy and sampling."""
from dataclasses import FrozenInstanceError, asdict
import json
from random import Random

import pytest

from synthetic_scenes.sampling.appearance.padding import sample_padding
from synthetic_scenes.sampling.constants.appearance import padding
from synthetic_scenes.sampling.policies.appearance.padding import PaddingPolicy
from synthetic_scenes.sampling.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])
def test_supported_styles_and_overrides(style):
    policy = PaddingPolicy(padding_variation_probability=1, region_padding_scale_range=[1.25, 1.25])
    assert policy.region_padding_scale_range == (1.25, 1.25)
    result = sample_padding(Random(1), style=style, mode="mixed", policy=policy)
    assert result == {"region_padding_scale": 1.25}
    GameAppearance.model_validate({"style": style, **result})


@pytest.mark.parametrize("style", ["unknown"])
def test_unsupported_styles_delegate_without_random_draw(style):
    rng = Random(1)
    state = rng.getstate()
    assert sample_padding(rng, style=style, mode="mixed", policy=PaddingPolicy()) == {}
    assert rng.getstate() == state


@pytest.mark.parametrize("style", padding.PADDING_ENABLED_STYLES)
def test_default_and_zero_probability_delegate(style):
    rng = Random(4)
    state = rng.getstate()
    assert sample_padding(rng, style=style, mode="default", policy=PaddingPolicy()) == {}
    assert rng.getstate() == state
    assert sample_padding(rng, style=style, mode="mixed", policy=PaddingPolicy(padding_variation_probability=0)) == {}
    with pytest.raises(ValueError, match="mode"):
        sample_padding(rng, style="classic", mode="unknown", policy=PaddingPolicy())


@pytest.mark.parametrize("style", padding.PADDING_ENABLED_STYLES)
def test_distributions_and_seeded_reproducibility(style):
    def draw(seed, policy):
        rng = Random(seed)
        return [sample_padding(rng, style=style, mode="mixed", policy=policy) for _ in range(6000)]
    policy = PaddingPolicy()
    results = draw(47, policy)
    assert results == draw(47, policy)
    scales = [result["region_padding_scale"] for result in results if result]
    assert .47 < len(scales) / len(results) < .53
    low, high = padding.PADDING_SCALE_RANGE
    assert all(low <= scale <= high for scale in scales)
    assert abs(sum(scales) / len(scales) - (low + high) / 2) < .04
    assert .23 < sum(scale < low + (high - low) / 4 for scale in scales) / len(scales) < .27
    custom = PaddingPolicy(padding_variation_probability=.75, region_padding_scale_range=(.7, 1.2))
    scales = [result["region_padding_scale"] for result in draw(7, custom) if result]
    assert .72 < len(scales) / 6000 < .78
    assert all(.7 <= scale <= 1.2 for scale in scales)


@pytest.mark.parametrize("kwargs", [
    {"padding_variation_probability": True}, {"padding_variation_probability": -0.1},
    {"padding_variation_probability": 1.1}, {"padding_variation_probability": float("nan")}, {"region_padding_scale_range": (2, .5)},
    {"region_padding_scale_range": (.49, 1)}, {"region_padding_scale_range": (1, 2.01)},
    {"region_padding_scale_range": (None, 1)}, {"region_padding_scale_range": (1, None)},
    {"region_padding_scale_range": (float("nan"), 1)}, {"region_padding_scale_range": (True, 1)},
    {"region_padding_scale_range": [1]}, {"region_padding_scale_range": "bad"},
])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        PaddingPolicy(**kwargs)


def test_composition_copy_freezing_and_json_round_trip():
    bounds = [.7, 1.2]
    component = PaddingPolicy(padding_variation_probability=1, region_padding_scale_range=bounds)
    composed = AppearancePolicy(padding=component)
    bounds[0] = .8
    assert composed.padding.padding_variation_probability == 1
    assert composed.padding.region_padding_scale_range == (.7, 1.2)
    with pytest.raises(FrozenInstanceError):
        component.padding_variation_probability = 0
    with pytest.raises(FrozenInstanceError):
        composed.padding = component
    with pytest.raises(ValueError):
        AppearancePolicy(padding="invalid")
    restored = AppearancePolicy(**json.loads(json.dumps(asdict(composed), sort_keys=True)))
    assert asdict(restored) == asdict(composed)
    first, second = Random(9), Random(9)
    assert [sample_padding(first, style="rounded", mode="mixed", policy=composed.padding) for _ in range(30)] == [
        sample_padding(second, style="rounded", mode="mixed", policy=restored.padding) for _ in range(30)]
