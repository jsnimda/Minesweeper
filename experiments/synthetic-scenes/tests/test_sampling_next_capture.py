"""Capture policy and sampling contracts."""
import json
from random import Random

import pytest
from PIL import Image

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.sampling_next.capture import sample_capture
from synthetic_scenes.sampling_next.constants import capture as defaults
from synthetic_scenes.sampling_next.policies.capture import CapturePolicy


def test_defaults_reproducibility_and_augmentation():
    policy = CapturePolicy()
    result = sample_capture(Random(42), policy=policy)
    assert result == sample_capture(Random(42), policy=policy)
    assert defaults.RESIZE_RANGE[0] <= result["parameters"]["resize_factor"] <= defaults.RESIZE_RANGE[1]
    assert result["parameters"]["resampling"] == Image.Resampling.LANCZOS
    assert result["metadata"]["resampling"] == "LANCZOS"
    json.dumps(result["metadata"])
    image = Image.new("RGB", (20, 20))
    augment_scene(image, {"boards": []}, **result["parameters"])


def test_overrides_and_json_roundtrip():
    blur = {0.5: 1}
    policy = CapturePolicy(resize_range=(1, 1), resampling_weights={"BICUBIC": 1}, blur_weights=blur,
                           jpeg_quality_weights={None: 0, 80: 1}, brightness_range=(0.8, 0.8), contrast_range=(1.2, 1.2))
    blur[0.5] = 0
    restored = CapturePolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    result = sample_capture(Random(8), policy=restored, extent=True)
    assert result["parameters"] == {"resize_factor": 1, "resampling": Image.Resampling.BICUBIC, "blur": 0.5,
                                    "jpeg_quality": 80, "brightness": 0.8, "contrast": 1.2}


@pytest.mark.parametrize("settings", [
    {"resize_range": (0, 1)}, {"resize_range": (2, 1)}, {"brightness_range": (-1, 1)},
    {"contrast_range": (0, float("inf"))}, {"blur_weights": {-1: 1}}, {"blur_weights": {0: 0}},
    {"jpeg_quality_weights": {101: 1}}, {"jpeg_quality_weights": {True: 1}},
    {"resampling_weights": {"INVALID": 1}},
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
    policy = CapturePolicy(resampling_weights={"LANCZOS": 2, "NEAREST": 3, "BICUBIC": 1})
    restored = CapturePolicy.from_dict(json.loads(json.dumps(policy.to_dict(), sort_keys=True)))
    reordered = CapturePolicy(resampling_weights={"BICUBIC": 1, "NEAREST": 3, "LANCZOS": 2})
    for seed in range(30):
        expected = sample_capture(Random(seed), policy=policy)
        assert sample_capture(Random(seed), policy=restored) == expected
        assert sample_capture(Random(seed), policy=reordered) == expected
