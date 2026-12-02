"""Configurable game-region background and padding sampling."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as appearance
from synthetic_scenes.sampling.minesweeper import background_sampling as background
from synthetic_scenes.sampling.minesweeper import padding_sampling as padding
from synthetic_scenes.minesweeper.colors import relative_luminance


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def test_defaults_reuse_existing_background_and_padding_policies():
    policy = appearance.resolve_appearance_policy()
    assert policy['region_background_mode_weights'] == background.BACKGROUND_MODE_WEIGHTS
    assert policy['region_background_brightness_weights'] == background.BACKGROUND_BRIGHTNESS_WEIGHTS
    assert policy['region_padding_mode_weights'] == padding.PADDING_MODE_WEIGHTS
    assert policy['region_padding_scale_range'] == padding.PADDING_SCALE_RANGE


def test_overrides_are_detached_and_keep_other_style_defaults():
    options = {'region_background_mode_weights': {'custom': 1},
        'region_background_brightness_weights': {'classic': {'dark': 1}},
        'region_padding_mode_weights': {'custom': 1}, 'region_padding_scale_range': (.8, 1.2),
        'color_perturbation': {'probability': 0.}}
    before = deepcopy(options)
    policy = appearance.resolve_appearance_policy(options)
    assert options == before and policy['region_background_brightness_weights']['classic'] == {'dark': 1}
    assert policy['region_background_brightness_weights']['rounded'] == background.BACKGROUND_BRIGHTNESS_WEIGHTS['rounded']
    options['region_background_brightness_weights']['classic']['dark'] = 0
    assert policy['region_background_brightness_weights']['classic'] == {'dark': 1}


@pytest.mark.parametrize('style', STYLES)
def test_custom_background_uses_style_weights_and_configured_perturbation(style):
    policy = appearance.resolve_appearance_policy({'region_background_mode_weights': {'custom': 1},
        'region_background_brightness_weights': {style: {'light': 1}},
        'color_perturbation': {'probability': 0.}})
    first, second = random.Random(9), random.Random(9)
    def draw(rng):
        return background.sample_region_background(style, rng,
            mode_weights=policy['region_background_mode_weights'],
            brightness_weights=policy['region_background_brightness_weights'][style],
            perturbation=policy['color_perturbation'])
    value = draw(first)
    assert value == draw(second) and first.getstate() == second.getstate()
    if style in ('google', 'flat'):
        assert relative_luminance(value) <= background.BACKGROUND_MAX_LUMINANCE
    else:
        assert value in background._COLOR_GROUPS['light']


@pytest.mark.parametrize('style', STYLES)
def test_padding_override_and_flush_style_noop(style):
    policy = appearance.resolve_appearance_policy({'region_padding_mode_weights': {'custom': 1},
                                                   'region_padding_scale_range': (1.75, 1.75)})
    rng = random.Random(5)
    state = rng.getstate()
    value = padding.sample_region_padding_scale(style, rng, mode_weights=policy['region_padding_mode_weights'],
                                                scale_range=policy['region_padding_scale_range'])
    assert value == (1. if style in ('google', 'flat') else 1.75)
    assert (rng.getstate() == state) == (style in ('google', 'flat'))


@pytest.mark.parametrize('background_enabled,padding_enabled', [(True, False), (False, True), (True, True)])
def test_independent_draws_and_concrete_override_precedence(monkeypatch, background_enabled, padding_enabled):
    calls = []
    monkeypatch.setattr(appearance, '_font', lambda *args: {})
    monkeypatch.setattr(appearance, '_symbol', lambda *args: {})
    monkeypatch.setattr(appearance, '_surface', lambda *args: {})
    monkeypatch.setattr(appearance, 'sample_region_background',
                        lambda *args, **kwargs: calls.append(('background', kwargs)) or '#123456')
    monkeypatch.setattr(appearance, 'sample_region_padding_scale',
                        lambda *args, **kwargs: calls.append(('padding', kwargs)) or 1.5)
    options = {'board_style_weights': {'rounded': 1}, 'colors_enabled': False,
        'region_background_enabled': background_enabled, 'region_padding_enabled': padding_enabled,
        'overrides': {'region_background': '#abcdef', 'region_padding_scale': 1.25}}
    policy = appearance.resolve_appearance_policy(options)
    result = appearance.sample_appearance(random.Random(7), policy, split='train', cell_size=24)
    assert result['region_background'] == '#abcdef' and result['region_padding_scale'] == 1.25
    assert [name for name, _ in calls] == (['background'] if background_enabled else []) + (['padding'] if padding_enabled else [])
    if background_enabled:
        assert calls[0][1]['perturbation'] == policy['color_perturbation']


@pytest.mark.parametrize('options', [
    {'region_background_mode_weights': {'other': 1}}, {'region_padding_mode_weights': {'custom': 0}},
    {'region_background_brightness_weights': {'unknown': {'dark': 1}}},
    {'region_background_brightness_weights': {'flat': {'dark': True}}},
    {'region_background_brightness_weights': {'google': {'purple': 1}}},
    {'region_background_brightness_weights': {'classic': {}}},
    {'region_padding_scale_range': (.4, 1.)}, {'region_padding_scale_range': (1., 2.1)},
    {'region_padding_scale_range': (1.5, 1.)}, {'region_padding_scale_range': (float('nan'), 1.)},
    {'overrides': {'region_background': 'invalid'}}, {'overrides': {'region_padding_scale': 2.1}},
])
def test_invalid_background_and_padding_policies(options):
    with pytest.raises(ValueError):
        appearance.resolve_appearance_policy(options)
