"""Detection capture configuration uses the shared resolved policy."""
from copy import deepcopy
import random

from PIL import Image
import pytest

from grid_detection.dataset.sampler import resolve_sampling
from grid_detection.dataset.sampling_config import SAMPLING_CONFIG
from synthetic_scenes.sampling.capture import sample_capture


def test_detection_capture_defaults_and_overrides():
    options = {'capture': {'resize_range': (.75, .75), 'resampling': ('BICUBIC',),
                           'brightness_range': (.8, .8), 'jpeg_quality_choices': (80,)}}
    before = deepcopy(options)
    policy = resolve_sampling(options)['capture']
    sample = sample_capture(random.Random(9), policy)
    assert sample['resize_factor'] == .75 and sample['resampling'] == Image.Resampling.BICUBIC
    assert sample['brightness'] == .8 and sample['jpeg_quality'] == 80
    assert policy['blur_choices'] == SAMPLING_CONFIG['capture']['blur_choices']
    assert options == before


@pytest.mark.parametrize('capture', [
    {'resize_range': (0., 1.)}, {'contrast_range': (float('inf'), float('inf'))},
    {'resampling': ('unknown',)}, {'jpeg_quality_choices': (False,)},
])
def test_invalid_detection_capture_rejected(capture):
    with pytest.raises(ValueError):
        resolve_sampling({'capture': capture})
