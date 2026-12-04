"""Detection configuration resolution and fingerprint round trips."""
from copy import deepcopy
import json

from grid_detection.dataset.sampler import resolve_sampling
from synthetic_scenes.provenance import canonical_fingerprint


def test_shared_appearance_customization_default_and_override():
    assert resolve_sampling()['appearance']['custom_probability'] == 1.0
    assert resolve_sampling({'appearance': {'custom_probability': .25}})['appearance']['custom_probability'] == .25


def test_surface_overrides_are_recorded_in_effective_policy():
    options = {'appearance': {'board_style_weights': {'rounded': 1},
                              'rounded_gap_ratio_range': (.1, .2),
                              'overrides': {'rounded_radius_ratio': .3}}}
    before = deepcopy(options)
    policy = resolve_sampling(options)['appearance']
    assert policy['board_style_weights'] == {'rounded': 1}
    assert policy['rounded_gap_ratio_range'] == (.1, .2)
    assert policy['overrides']['rounded_radius_ratio'] == .3 and options == before


def test_font_pool_overrides_are_recorded_in_effective_policy():
    options = {'appearance': {'font_category_weights': {'sans_serif': 1},
                              'font_pool_weights': {'validation': {'validation': 1}}}}
    policy = resolve_sampling(options)['appearance']
    assert policy['font_pool_weights']['validation'] == {'validation': 1}
    assert policy['font_pool_weights']['training'] == {'shared': 1.0, 'training': 1.0}


def test_symbol_policy_overrides_are_recorded():
    policy = resolve_sampling({'appearance': {'flag_design_weights': {'waving': 1},
        'windows7_mine_variant_weights': {'flower': 1}}})['appearance']
    assert policy['flag_design_weights'] == {'waving': 1}
    assert policy['windows7_mine_variant_weights'] == {'flower': 1}


def test_color_policy_overrides_are_recorded():
    policy = resolve_sampling({'appearance': {'board_color_mode_weights': {'default': 1},
        'color_perturbation': {'probability': 0.}}})['appearance']
    assert policy['board_color_mode_weights'] == {'default': 1}
    assert policy['color_perturbation']['probability'] == 0.


def test_symbol_color_policy_is_recorded():
    policy = resolve_sampling({'appearance': {'flag_color_mode_weights': {'two_color': 1}}})['appearance']
    assert policy['flag_color_mode_weights'] == {'two_color': 1}


def test_region_appearance_policy_is_recorded():
    options = {'region_background_mode_weights': {'custom': 1},
               'region_background_brightness_weights': {'classic': {'dark': 1}}}
    policy = resolve_sampling({'appearance': options})['appearance']
    assert policy['region_background_mode_weights'] == {'custom': 1}
    assert policy['region_background_brightness_weights']['classic'] == {'dark': 1}


def test_resolved_policy_records_overrides_and_detaches_nested_inputs():
    overrides = {'game_zoom': {1.5: 1}, 'capture': {'blur_choices': (0.,)}}
    initial = deepcopy(overrides)
    resolved = resolve_sampling(overrides)
    assert overrides == initial
    assert resolved['game_zoom'] == {1.5: 1}
    assert resolved['capture']['blur_choices'] == (0.,)
    assert 'brightness_range' in resolved['capture']
    digest = canonical_fingerprint(resolved)
    restored = resolve_sampling(json.loads(json.dumps(resolved)))
    assert canonical_fingerprint(restored) == digest
    overrides['game_zoom'][1.5] = 0
    overrides['capture']['blur_choices'] = (1.,)
    assert canonical_fingerprint(resolved) == digest
