"""Capture policy validation, RNG use, and spatial annotation alignment."""
from copy import deepcopy
from io import BytesIO
import random

from PIL import Image, ImageEnhance, ImageFilter
import pytest

from synthetic_scenes.augmentation import adjust_image, augment_scene
from synthetic_scenes.sampling.capture import resolve_capture_policy, sample_capture


DEFAULTS = {'resize_range': (.65, 1.25), 'resampling': ('LANCZOS',),
            'blur_choices': (0., 0., .25, .5), 'brightness_range': (1., 1.),
            'contrast_range': (1., 1.), 'jpeg_quality_choices': (None, None, 85, 95)}


def test_defaults_and_overrides_are_detached():
    defaults = deepcopy(DEFAULTS)
    override = {'blur_choices': [0., 1., 1.], 'brightness_range': [.8, 1.2]}
    policy = resolve_capture_policy(defaults, override)
    assert policy == defaults | override
    override['blur_choices'].append(2.)
    defaults['resampling'] = ('NEAREST',)
    assert policy['blur_choices'] == [0., 1., 1.]
    assert policy['resampling'] == ('LANCZOS',)


@pytest.mark.parametrize('override', [
    {'resize_range': (0, 1)}, {'resize_range': (2, 1)}, {'resize_range': (1, float('inf'))},
    {'resize_range': (True, 1)}, {'blur_choices': ()}, {'blur_choices': (float('nan'),)},
    {'brightness_range': (-.1, 1)}, {'contrast_range': (1,)},
    {'jpeg_quality_choices': (True,)}, {'jpeg_quality_choices': (90.,)},
    {'jpeg_quality_choices': (0,)}, {'resampling': ('INVALID',)}, {'resampling': ([],)},
    {'unexpected': 1},
])
def test_invalid_policies_are_rejected(override):
    with pytest.raises(ValueError):
        resolve_capture_policy(DEFAULTS, override)


def test_extent_restrictions_and_fixed_resize():
    policy = resolve_capture_policy(DEFAULTS, {'resize_range': (1., 1.),
                                               'resampling': ('NEAREST', 'BILINEAR', 'BICUBIC')}, extent=True)
    assert policy['resize_range'] == (1., 1.)
    for override in ({'resize_range': (.9, 1.)}, {'resize_range': (1., 1.), 'resampling': ('LANCZOS',)},
                     {'resize_range': (1., 1.), 'resampling': ('BOX',)}):
        with pytest.raises(ValueError):
            resolve_capture_policy(DEFAULTS, override, extent=True)


def test_detection_draws_match_original_order_and_use_caller_rng():
    policy = resolve_capture_policy(DEFAULTS)
    rng, reference = random.Random(71), random.Random(71)
    state = random.getstate()
    sampled = sample_capture(rng, policy)
    assert sampled == {'resize_factor': reference.uniform(.65, 1.25), 'resampling': Image.Resampling.LANCZOS,
                       'blur': reference.choice((0., 0., .25, .5)), 'brightness': 1., 'contrast': 1.,
                       'jpeg_quality': reference.choice((None, None, 85, 95))}
    assert rng.getstate() == reference.getstate() and random.getstate() == state


def test_constant_choices_do_not_advance_rng():
    policy = resolve_capture_policy(DEFAULTS, {'resize_range': (1., 1.), 'blur_choices': (0.,),
                                              'jpeg_quality_choices': (None,)})
    rng = random.Random(3)
    state = rng.getstate()
    assert sample_capture(rng, policy)['resampling'] == Image.Resampling.LANCZOS
    assert rng.getstate() == state


def test_adjustment_order_and_jpeg():
    image = Image.new('RGB', (8, 6), '#abcdef')
    result = adjust_image(image, blur=.3, brightness=.8, contrast=1.1, jpeg_quality=85)
    expected = ImageEnhance.Contrast(ImageEnhance.Brightness(
        image.filter(ImageFilter.GaussianBlur(.3))).enhance(.8)).enhance(1.1)
    data = BytesIO()
    expected.save(data, format='JPEG', quality=85)
    data.seek(0)
    with Image.open(data) as decoded:
        assert result.tobytes() == decoded.convert('RGB').tobytes()


@pytest.mark.parametrize('kwargs', [
    {'resize_factor': float('nan')}, {'resize_factor': True}, {'blur': float('inf')},
    {'brightness': -1}, {'contrast': True}, {'jpeg_quality': 75.0},
    {'jpeg_quality': True}, {'resampling': 'LANCZOS'},
])
def test_invalid_direct_augmentation_is_rejected(kwargs):
    with pytest.raises(ValueError):
        augment_scene(Image.new('RGB', (4, 4)), {'boards': []}, **kwargs)


@pytest.mark.parametrize('kwargs', [{'blur': float('nan')}, {'brightness': True},
                                    {'contrast': -1}, {'jpeg_quality': 90.0}])
def test_invalid_direct_adjustment_is_rejected(kwargs):
    with pytest.raises(ValueError):
        adjust_image(Image.new('RGB', (4, 4)), **kwargs)


def test_resize_transforms_fractional_edges_without_cell_boxes():
    image = Image.new('RGB', (30, 20))
    metadata = {'size': image.size, 'boards': [{'board_id': 'same', 'boxes': {'grid': (3, 4, 24, 14)},
                'x_edges': [3, 13.5, 24], 'y_edges': [4, 14], 'grid_origin': (3, 4),
                'window_box': (1, 2, 29, 19)}]}
    before = deepcopy(metadata)
    result, transformed = augment_scene(image, metadata, resize_factor=.63)
    board = transformed['boards'][0]
    sx, sy = 19 / 30, 13 / 20
    assert result.size == (19, 13) and transformed['size'] == result.size
    assert board['board_id'] == 'same'
    assert board['boxes']['grid'] == pytest.approx((3*sx, 4*sy, 24*sx, 14*sy))
    assert board['x_edges'] == pytest.approx([3*sx, 13.5*sx, 24*sx])
    assert board['y_edges'] == pytest.approx([4*sy, 14*sy])
    assert board['window_box'] == pytest.approx((sx, 2*sy, 29*sx, 19*sy))
    assert board['grid_origin'] == pytest.approx((3*sx, 4*sy))
    assert transformed['augmentations'][-1]['actual_scale'] == (sx, sy)
    assert metadata == before
