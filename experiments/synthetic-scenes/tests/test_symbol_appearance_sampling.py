"""Flag and mine appearance policies and design-specific parameters."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.sampling.minesweeper import flag_sampling as flag
from synthetic_scenes.sampling.minesweeper import mine_sampling as mine


def test_symbol_defaults_reuse_existing_constants():
    policy = sampling.resolve_appearance_policy()
    assert policy['independent_flag_probability'] == policy['independent_mine_probability'] == .5
    for prefix, module in (('flag', flag), ('mine', mine)):
        for suffix in ('design_weights', 'flip_probability', 'rotation_probability', 'rotation_range',
                       'stroke_width_range', 'scale_range', 'distortion_probability', 'sx_range', 'sy_range',
                       'displacement_probability', 'dx_range', 'dy_range'):
            assert policy[f'{prefix}_{suffix}'] == getattr(module, f'{prefix}_{suffix}'.upper())
    assert policy['flag_base_weights'] == flag.FLAG_BASE_WEIGHTS
    assert policy['windows7_mine_variant_weights'] == {'classic': .5, 'flower': .5}


@pytest.mark.parametrize('prefix', ['flag', 'mine'])
def test_independence_gate_and_deterministic_rng(prefix):
    policy = sampling.resolve_appearance_policy({f'independent_{prefix}_probability': 0.})
    assert sampling._symbol(random.Random(5), policy, prefix) == {}
    policy = sampling.resolve_appearance_policy({f'independent_{prefix}_probability': 1.})
    first, second = random.Random(71), random.Random(71)
    assert sampling._symbol(first, policy, prefix) == sampling._symbol(second, policy, prefix)
    assert first.getstate() == second.getstate()


@pytest.mark.parametrize('design', list(flag.FLAG_DESIGN_WEIGHTS))
def test_flag_designs_and_transformation_overrides(design):
    options = {'flag_design_weights': {design: 1}, 'independent_flag_probability': 1.,
        'flag_base_weights': {'stepped': 1}, 'flag_scale_range': (.6, .6),
        'flag_stroke_width_range': (.06, .06), 'flag_flip_probability': 1.,
        'flag_rotation_probability': 1., 'flag_rotation_range': (10., 10.),
        'flag_distortion_probability': 1., 'flag_sx_range': (.9, .9), 'flag_sy_range': (1.1, 1.1),
        'flag_displacement_probability': 1., 'flag_dx_range': (.03, .03), 'flag_dy_range': (-.02, -.02)}
    before = deepcopy(options)
    policy = sampling.resolve_appearance_policy(options)
    result = sampling._symbol(random.Random(9), policy, 'flag')
    assert result['flag_design'] == design and result['flag_flip'] is True
    assert (result['flag_scale'], result['flag_stroke_width'], result['flag_rotation']) == (.6, .06, 10.)
    assert (result['flag_sx'], result['flag_sy'], result['flag_dx'], result['flag_dy']) == (.9, 1.1, .03, -.02)
    assert ('flag_base' in result) == (design == 'classic')
    if design == 'classic': assert result['flag_base'] == 'stepped'
    assert options == before


@pytest.mark.parametrize('design', list(mine.MINE_DESIGN_WEIGHTS))
def test_mine_designs_sample_stroke_only_where_used(design):
    options = {'mine_design_weights': {design: 1}, 'independent_mine_probability': 1.,
               'mine_stroke_width_range': (.06, .06)}
    result = sampling._symbol(random.Random(4), sampling.resolve_appearance_policy(options), 'mine')
    assert result['mine_design'] == design
    assert ('mine_stroke_width' in result) == (design in mine.STROKED_MINE_DESIGNS)
    if design in mine.STROKED_MINE_DESIGNS: assert result['mine_stroke_width'] == .06


def test_mine_transform_overrides_with_concrete_design():
    options = {'independent_mine_probability': 0., 'overrides': {'mine_design': 'outline'},
        'mine_scale_range': (.7, .7), 'mine_stroke_width_range': (.05, .05),
        'mine_flip_probability': 1., 'mine_rotation_probability': 1., 'mine_rotation_range': (-9., -9.),
        'mine_distortion_probability': 1., 'mine_sx_range': (.95, .95), 'mine_sy_range': (1.05, 1.05),
        'mine_displacement_probability': 1., 'mine_dx_range': (.03, .03), 'mine_dy_range': (-.04, -.04)}
    result = sampling._symbol(random.Random(4), sampling.resolve_appearance_policy(options), 'mine')
    assert result == {'mine_design': 'outline', 'mine_sx': .95, 'mine_sy': 1.05,
        'mine_dx': .03, 'mine_dy': -.04, 'mine_scale': .7, 'mine_stroke_width': .05,
        'mine_flip': True, 'mine_rotation': -9.}


def test_concrete_design_controls_parameter_applicability(monkeypatch):
    monkeypatch.setattr(sampling, '_font', lambda *args: {})
    options = {'board_style_weights': {'flat': 1}, 'colors_enabled': False,
        'region_background_enabled': False, 'region_padding_enabled': False,
        'flag_design_weights': {'classic': 1}, 'mine_design_weights': {'outline': 1},
        'overrides': {'flag_design': 'waving', 'flag_base': 'stepped',
                      'mine_design': 'naval', 'mine_stroke_width': .07}}
    policy = sampling.resolve_appearance_policy(options)
    result = sampling.sample_appearance(random.Random(8), policy, split='train', cell_size=24)
    assert result['flag_design'] == 'waving' and 'flag_base' not in result
    assert result['mine_design'] == 'naval' and 'mine_stroke_width' not in result
    assert options['overrides']['flag_base'] == 'stepped'


def test_explicit_none_design_keeps_builtin_symbol_parameters_out(monkeypatch):
    monkeypatch.setattr(sampling, '_font', lambda *args: {})
    policy = sampling.resolve_appearance_policy({'board_style_weights': {'flat': 1},
        'colors_enabled': False, 'region_background_enabled': False, 'region_padding_enabled': False,
        'overrides': {'flag_design': None, 'flag_scale': .8, 'mine_design': None, 'mine_rotation': 10.}})
    result = sampling.sample_appearance(random.Random(1), policy, split='train', cell_size=24)
    assert result['flag_design'] is None and result['mine_design'] is None
    assert 'flag_scale' not in result and 'mine_rotation' not in result


def test_windows7_variant_default_order_and_configurable_weights():
    default = sampling.resolve_appearance_policy()
    rng, reference = random.Random(10), random.Random(10)
    result = sampling._surface(rng, default, 'windows7')
    reference.random()
    sampling.choose(reference, default['windows7_lighting_style_weights'])
    assert result['mine_variant'] == reference.choice(('classic', 'flower'))
    assert rng.getstate() == reference.getstate()
    policy = sampling.resolve_appearance_policy({'windows7_mine_variant_weights': {'flower': 1}})
    assert sampling._surface(random.Random(1), policy, 'windows7')['mine_variant'] == 'flower'


def test_concrete_windows7_variant_is_style_specific(monkeypatch):
    monkeypatch.setattr(sampling, '_font', lambda *args: {})
    common = {'colors_enabled': False, 'region_background_enabled': False, 'region_padding_enabled': False,
              'overrides': {'mine_variant': 'flower'}}
    for style in ('windows7', 'classic'):
        policy = sampling.resolve_appearance_policy(common | {'board_style_weights': {style: 1}})
        result = sampling.sample_appearance(random.Random(5), policy, split='train', cell_size=24)
        if style == 'windows7':
            assert result['mine_variant'] == 'flower'
        else:
            assert 'mine_variant' not in result


@pytest.mark.parametrize('options', [
    {'flag_design_weights': {'unknown': 1}}, {'mine_design_weights': {'circle': -1}},
    {'flag_base_weights': {'bad': 1}}, {'windows7_mine_variant_weights': {'flower': 0}},
    {'independent_flag_probability': -1}, {'mine_rotation_probability': True},
    {'flag_scale_range': (0., 1.)}, {'mine_stroke_width_range': (.1, 0.)},
    {'mine_sx_range': (-1., 1.)}, {'flag_rotation_range': (0., float('inf'))},
    {'overrides': {'mine_design': 'bad'}}, {'overrides': {'flag_base': 'bad'}},
    {'board_style_weights': {'flat': 1}, 'overrides': {'mine_variant': 'bad'}},
])
def test_invalid_symbol_policies_are_rejected(options):
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy(options)
