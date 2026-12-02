"""Surface sampling policies, style isolation and configuration overrides."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.sampling.minesweeper import surface_sampling as surface


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def test_default_surface_policies_come_from_shared_constants():
    policy = sampling.resolve_appearance_policy()
    for name in (
        'BOARD_STYLE_WEIGHTS', 'CLASSIC_BEVEL_VARIATION_PROBABILITY', 'CLASSIC_BEVEL_RATIO_RANGE',
        'CLASSIC_BORDER_VARIATION_PROBABILITY', 'CLASSIC_BORDER_RATIO_RANGE',
        'CLASSIC_REVEALED_BORDER_WEIGHTS', 'WINDOWS7_COVERED_SHADOW_PROBABILITY',
        'WINDOWS7_LIGHTING_STYLE_WEIGHTS', 'MICROSOFT_GAP_VARIATION_PROBABILITY',
        'MICROSOFT_GAP_RATIO_RANGE', 'MICROSOFT_ELEVATION_PROBABILITY',
        'MICROSOFT_ELEVATION_VARIATION_PROBABILITY', 'MICROSOFT_ELEVATION_RATIO_RANGE',
        'GOOGLE_BOUNDARY_MODE_WEIGHTS', 'GOOGLE_BOUNDARY_VARIATION_PROBABILITY',
        'GOOGLE_BOUNDARY_RATIO_RANGE', 'FLAT_BORDER_VARIATION_PROBABILITY', 'FLAT_BORDER_RATIO_RANGE',
        'ROUNDED_GAP_VARIATION_PROBABILITY', 'ROUNDED_GAP_RATIO_RANGE',
        'ROUNDED_RADIUS_VARIATION_PROBABILITY', 'ROUNDED_RADIUS_RATIO_RANGE',
    ):
        assert policy[name.lower()] == getattr(surface, name)


@pytest.mark.parametrize('style', STYLES)
def test_style_sampler_is_deterministic_and_only_emits_applicable_fields(style):
    policy = sampling.resolve_appearance_policy()
    before = deepcopy(policy)
    first, second = random.Random(143), random.Random(143)
    values = sampling._surface(first, policy, style)
    assert values == sampling._surface(second, policy, style)
    assert first.getstate() == second.getstate()
    assert set(values) <= surface.SURFACE_FIELDS_BY_STYLE[style]
    assert policy == before


@pytest.mark.parametrize('style', STYLES)
def test_concrete_surface_overrides_only_apply_to_selected_style(style, monkeypatch):
    monkeypatch.setattr(sampling, '_font', lambda *args: {})
    monkeypatch.setattr(sampling, '_symbol', lambda *args: {})
    overrides = {'board_style_weights': {style: 1}, 'colors_enabled': False,
                 'region_background_enabled': False, 'region_padding_enabled': False,
                 'overrides': {'microsoft_gap_ratio': .42, 'rounded_gap_ratio': .37}}
    before = deepcopy(overrides)
    policy = sampling.resolve_appearance_policy(overrides)
    result = sampling.sample_appearance(random.Random(5), policy, split='train', cell_size=24)
    assert result['style'] == style
    assert ('microsoft_gap_ratio' in result) == (style == 'microsoft')
    assert ('rounded_gap_ratio' in result) == (style == 'rounded')
    if style == 'microsoft': assert result['microsoft_gap_ratio'] == .42
    if style == 'rounded': assert result['rounded_gap_ratio'] == .37
    assert overrides == before
    assert policy['overrides'] == before['overrides']


def test_surface_weight_probability_and_range_overrides():
    options = {'classic_revealed_border_weights': {'bottom_right': 1},
               'classic_bevel_variation_probability': 1., 'classic_bevel_ratio_range': (.13, .13),
               'classic_border_variation_probability': 0.}
    policy = sampling.resolve_appearance_policy(options)
    result = sampling._surface(random.Random(2), policy, 'classic')
    assert result == {'classic_border_orientation': 'bottom_right', 'classic_bevel_ratio': .13}
    assert all(policy[key] == value for key, value in options.items())


@pytest.mark.parametrize('style,prefix,field,value', [
    ('classic', 'classic_border', 'classic_border_ratio', .05),
    ('microsoft', 'microsoft_gap', 'microsoft_gap_ratio', .12),
    ('google', 'google_boundary', 'boundary_ratio', .12),
    ('flat', 'flat_border', 'flat_border_ratio', .05),
    ('rounded', 'rounded_gap', 'rounded_gap_ratio', .12),
    ('rounded', 'rounded_radius', 'rounded_radius_ratio', .12),
])
def test_style_ratio_gate_and_range_override(style, prefix, field, value):
    policy = sampling.resolve_appearance_policy({prefix + '_variation_probability': 1.,
                                                  prefix + '_ratio_range': (value, value)})
    assert sampling._surface(random.Random(10), policy, style)[field] == value
    policy = sampling.resolve_appearance_policy({prefix + '_variation_probability': 0.})
    assert field not in sampling._surface(random.Random(10), policy, style)


def test_windows7_and_google_categorical_overrides():
    policy = sampling.resolve_appearance_policy({'windows7_covered_shadow_probability': 0.,
        'windows7_lighting_style_weights': {'radial': 1}, 'google_boundary_mode_weights': {'covered': 1}})
    windows = sampling._surface(random.Random(7), policy, 'windows7')
    assert windows['windows7_covered_shadow'] is False and windows['windows7_lighting_style'] == 'radial'
    assert sampling._surface(random.Random(7), policy, 'google')['google_boundary_mode'] == 'covered'


@pytest.mark.parametrize('enabled', [True, False])
def test_concrete_microsoft_elevation_controls_ratio_sampling(enabled):
    options = {'microsoft_elevation_probability': 0. if enabled else 1.,
               'microsoft_elevation_variation_probability': 1.,
               'microsoft_elevation_ratio_range': (.07, .07),
               'overrides': {'microsoft_elevation': enabled}}
    result = sampling._surface(random.Random(4), sampling.resolve_appearance_policy(options), 'microsoft')
    assert result['microsoft_elevation'] is enabled
    assert ('microsoft_elevation_ratio' in result) is enabled
    if enabled: assert result['microsoft_elevation_ratio'] == .07


@pytest.mark.parametrize('options', [
    {'board_style_weights': {'unknown': 1}}, {'classic_revealed_border_weights': {'bad': 1}},
    {'windows7_lighting_style_weights': {'radial': -1}}, {'google_boundary_mode_weights': {'none': 0}},
    {'flat_border_variation_probability': True}, {'microsoft_gap_variation_probability': 1.1},
    {'rounded_gap_ratio_range': (0., .2)}, {'flat_border_ratio_range': (.01, 1.)},
    {'google_boundary_ratio_range': (.1, .3)}, {'classic_bevel_ratio_range': (0., float('inf'))},
    {'rounded_radius_ratio_range': (10**400, 10**400)},
    {'overrides': {'rounded_gap_ratio': 0.}}, {'overrides': {'microsoft_elevation': 1}},
])
def test_invalid_surface_configuration_rejected(options):
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy(options)
