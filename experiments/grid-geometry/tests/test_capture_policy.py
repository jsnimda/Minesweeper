"""Geometry capture defaults retain the original fractional-crop policy."""
import random

from PIL import Image
import pytest

from grid_geometry.dataset.sampling_config import CAPTURE_POLICY, GenerationConfig
from synthetic_scenes.sampling.capture import sample_capture


def test_default_capture_draw_order_and_distribution():
    config = GenerationConfig()
    assert config.capture == CAPTURE_POLICY
    rng, reference = random.Random(27), random.Random(27)
    sampled = sample_capture(rng, config.capture)
    expected_method = reference.choice((Image.Resampling.BILINEAR, Image.Resampling.BICUBIC))
    assert sampled == {'resize_factor': 1., 'resampling': expected_method,
                       'blur': reference.choice((0., 0., 0., .25, .5)),
                       'brightness': reference.uniform(.95, 1.05),
                       'contrast': reference.uniform(.95, 1.05), 'jpeg_quality': None}
    assert rng.getstate() == reference.getstate()


def test_fractional_crop_capture_overrides():
    config = GenerationConfig(capture={'resampling': ('NEAREST',), 'blur_choices': (.5,),
                                       'jpeg_quality_choices': (90,)})
    sampled = sample_capture(random.Random(3), config.capture)
    assert sampled['resize_factor'] == 1.
    assert sampled['resampling'] == Image.Resampling.NEAREST
    assert sampled['blur'] == .5 and sampled['jpeg_quality'] == 90
    assert config.capture['brightness_range'] == (.95, 1.05)


@pytest.mark.parametrize('capture', [
    {'resampling': ('LANCZOS',)}, {'resampling': ('HAMMING',)},
    {'resize_range': (.9, 1.)}, {'blur_choices': (True,)},
    {'jpeg_quality_choices': (101,)},
])
def test_invalid_fractional_crop_capture_rejected(capture):
    with pytest.raises(ValueError):
        GenerationConfig(capture=capture)
