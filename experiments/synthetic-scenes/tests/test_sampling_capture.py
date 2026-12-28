"""Capture policy and sampling contracts."""
import json
from random import Random

import pytest
from PIL import Image

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.sampling.capture import sample_capture
from synthetic_scenes.sampling.constants import capture as defaults
from synthetic_scenes.sampling.policies.capture import CapturePolicy


def test_defaults_reproducibility_and_augmentation():
    policy = CapturePolicy()
    result = sample_capture(Random(42), policy=policy)
    assert result == sample_capture(Random(42), policy=policy)
    assert defaults.RESIZE_RANGE[0] <= result["parameters"]["resize_factor"] <= defaults.RESIZE_RANGE[1]
    assert result["metadata"]["resampling"] in defaults.UPSAMPLING_WEIGHTS
    assert result["parameters"]["resampling"] == result["metadata"]["resampling"]
    json.dumps(result["metadata"])
    image = Image.new("RGB", (20, 20))
    augment_scene(image, {"boards": []}, **result["parameters"])


def test_overrides_and_json_roundtrip():
    blur = {0.5: 1}
    policy = CapturePolicy(resize_range=(1, 1), upsampling_weights={"bicubic": 1}, blur_weights=blur,
                           jpeg_quality_weights={None: 0, 80: 1}, brightness_range=(0.8, 0.8), contrast_range=(1.2, 1.2))
    blur[0.5] = 0
    restored = CapturePolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    result = sample_capture(Random(8), policy=restored, extent=True)
    assert result["parameters"] == {"resize_factor": 1, "resampling": "bicubic", "blur": 0.5,
                                    "jpeg_quality": 80, "brightness": 0.8, "contrast": 1.2}


@pytest.mark.parametrize("settings", [
    {"resize_range": (0, 1)}, {"resize_range": (2, 1)}, {"brightness_range": (-1, 1)},
    {"contrast_range": (0, float("inf"))}, {"blur_weights": {-1: 1}}, {"blur_weights": {0: 0}},
    {"jpeg_quality_weights": {101: 1}}, {"jpeg_quality_weights": {True: 1}},
    {"upsampling_weights": {"INVALID": 1}},
    *({"resize_probability": value} for value in (-.1, 1.1, True, float("nan"), float("inf"), "0.5")),
])
def test_invalid_policy(settings):
    with pytest.raises(ValueError):
        CapturePolicy(**settings)


def test_fixed_extent_restrictions():
    with pytest.raises(ValueError, match="resize"):
        sample_capture(Random(1), policy=CapturePolicy(), extent=True)
    with pytest.raises(ValueError, match="resampling"):
        sample_capture(Random(1), policy=CapturePolicy(resize_range=(1, 1)), extent=True)


def test_weighted_choices():
    policy = CapturePolicy(blur_weights={0.0: 0, 2.0: 1}, jpeg_quality_weights={None: 1, 95: 0})
    result = sample_capture(Random(1), policy=policy)
    assert result["parameters"]["blur"] == 2.0
    assert result["parameters"]["jpeg_quality"] is None


def test_resampling_order_is_stable_after_sorted_json_roundtrip():
    policy = CapturePolicy(upsampling_weights={"lanczos": 2, "nearest": 3, "bicubic": 1})
    restored = CapturePolicy.from_dict(json.loads(json.dumps(policy.to_dict(), sort_keys=True)))
    reordered = CapturePolicy(upsampling_weights={"bicubic": 1, "nearest": 3, "lanczos": 2})
    for seed in range(30):
        expected = sample_capture(Random(seed), policy=policy)
        assert sample_capture(Random(seed), policy=restored) == expected
        assert sample_capture(Random(seed), policy=reordered) == expected


def test_default_capture_distribution():
    policy = CapturePolicy()
    assert policy.resize_probability == .5
    assert policy.resize_range == (.65, 1.25)
    assert policy.upsampling_weights == {"nearest": 25, "bilinear": 25, "bicubic": 25, "lanczos": 25, "mipmap": 0}
    assert "resampling_weights" not in policy.to_dict()
    assert policy.downsampling_weights == {"nearest": 0, "bilinear": 25, "bicubic": 25, "lanczos": 25, "mipmap": 25}
    assert policy.jpeg_quality_weights == {None: 70, 85: 10, 95: 20}
    assert policy.blur_weights == {0.: 100}
    assert policy.brightness_range == policy.contrast_range == (1., 1.)
    assert CapturePolicy().upsampling_weights is not policy.upsampling_weights


@pytest.mark.parametrize("probability,draw,expected", [
    (0, .0, 1.), (1, .99, .75), (.5, .25, .75), (.5, .75, 1.),
])
def test_resize_probability_branches(monkeypatch, probability, draw, expected):
    from synthetic_scenes.sampling import capture as sampler

    monkeypatch.setattr(sampler, "choose", lambda rng, weights, **kwargs: next(key for key, value in weights.items() if value > 0))
    class Rng:
        def random(self):
            return draw

    policy = CapturePolicy(resize_probability=probability, resize_range=(.75, .75))
    assert sample_capture(Rng(), policy=policy)["parameters"]["resize_factor"] == expected


def test_saved_capture_requires_resize_probability_without_mutation():
    data = CapturePolicy(resize_range=(.75, .75)).to_dict()
    del data["resize_probability"]
    before = json.loads(json.dumps(data))
    with pytest.raises(ValueError, match="resize_probability"):
        CapturePolicy.from_dict(before)
    assert before == json.loads(json.dumps(data))


def test_zero_probability_allows_fixed_extent_with_supported_method():
    policy = CapturePolicy(resize_probability=0, resize_range=(.65, .8), upsampling_weights={"nearest": 1})
    assert sample_capture(Random(1), policy=policy, extent=True)["parameters"]["resize_factor"] == 1.0


@pytest.mark.parametrize("method", ["lanczos", "bicubic", "bilinear", "nearest", "mipmap"])
def test_custom_resampling_weights(method):
    policy = CapturePolicy(resize_probability=0, upsampling_weights={method: 1})
    result = sample_capture(Random(1), policy=policy)
    assert result["parameters"]["resampling"] == method
    assert result["metadata"]["resampling"] == method


@pytest.mark.parametrize("factor", [.5, 1., 2.])
def test_directional_weights(factor):
    policy = CapturePolicy(resize_probability=1, resize_range=(factor, factor),
                           upsampling_weights={"nearest": 1}, downsampling_weights={"bilinear": 1})
    assert CapturePolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    result = sample_capture(Random(4), policy=policy)
    assert result["metadata"]["resampling"] == ("bilinear" if factor < 1 else "nearest")


def test_custom_directional_exclusions():
    policy = CapturePolicy(resize_probability=1, resize_range=(.5, .5),
                           downsampling_weights={"nearest": 1, "mipmap": 0})
    assert sample_capture(Random(1), policy=policy)["parameters"]["resampling"] == "nearest"


def test_deferred_resize_selects_only_when_downsampling():
    from synthetic_scenes.sampling.capture import resolve_downsampling
    initial = "nearest"
    for scale in (.5, 1., 2.):
        method = resolve_downsampling(Random(4), initial, scale=scale, downsampling_weights={"lanczos": 1})
        assert method == ("lanczos" if scale < 1 else initial)


def test_removed_single_distribution_is_rejected():
    with pytest.raises(TypeError):
        CapturePolicy(resampling_weights={"nearest": 1})
    data = CapturePolicy().to_dict()
    data["resampling_weights"] = {"nearest": 1}
    with pytest.raises(TypeError):
        CapturePolicy.from_dict(data)


@pytest.mark.parametrize("field", ["upsampling_weights", "downsampling_weights"])
def test_directional_weights_cannot_be_none(field):
    with pytest.raises(ValueError, match=field):
        CapturePolicy(**{field: None})


@pytest.mark.parametrize("missing", ["upsampling_weights", "downsampling_weights"])
def test_incomplete_directional_snapshot_rejected(missing):
    data = CapturePolicy().to_dict()
    del data[missing]
    with pytest.raises(ValueError, match=missing):
        CapturePolicy.from_dict(data)


@pytest.mark.parametrize("weight", [-1, float("nan"), float("inf"), 0])
def test_invalid_directional_weight(weight):
    with pytest.raises(ValueError):
        CapturePolicy(downsampling_weights={"mipmap": weight})


@pytest.mark.parametrize("factor", [.75, 1.25])
def test_directional_frequencies(factor):
    from collections import Counter

    policy = CapturePolicy(resize_probability=1, resize_range=(factor, factor))
    weights = policy.downsampling_weights if factor < 1 else policy.upsampling_weights

    def draws():
        rng = Random(20261228)
        return [sample_capture(rng, policy=policy)["parameters"]["resampling"] for _ in range(20000)]

    sequence = draws()
    assert sequence == draws()
    counts = Counter(sequence)
    for method, weight in weights.items():
        assert counts[method] == 0 if not weight else abs(counts[method] - 5000) < 250
