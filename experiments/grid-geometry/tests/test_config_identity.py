"""Geometry generation settings retain effective, detached policies."""
from dataclasses import asdict
import json

from grid_geometry.dataset.sampling_config import GenerationConfig
from synthetic_scenes.provenance import canonical_fingerprint


def test_shared_appearance_customization_default_and_override():
    assert GenerationConfig().appearance['custom_probability'] == 1.0
    assert GenerationConfig(appearance={'custom_probability': 0.}).appearance['custom_probability'] == 0.


def test_surface_overrides_are_recorded_in_effective_policy():
    options = {'board_style_weights': {'microsoft': 1}, 'microsoft_gap_variation_probability': 1.,
               'overrides': {'microsoft_gap_ratio': .2}}
    config = GenerationConfig(appearance=options)
    saved = asdict(config)['appearance']
    assert saved['board_style_weights'] == {'microsoft': 1}
    assert saved['microsoft_gap_variation_probability'] == 1.
    assert saved['overrides']['microsoft_gap_ratio'] == .2
    options['overrides']['microsoft_gap_ratio'] = .3
    assert config.appearance['overrides']['microsoft_gap_ratio'] == .2


def test_font_pool_overrides_are_recorded_in_effective_policy():
    config = GenerationConfig(appearance={'font_category_weights': {'sans_serif': 1},
        'font_pool_weights': {'test': {'test': 1}}})
    assert asdict(config)['appearance']['font_pool_weights']['test'] == {'test': 1}


def test_symbol_policy_overrides_are_recorded():
    config = GenerationConfig(appearance={'mine_design_weights': {'outline': 1},
        'mine_stroke_width_range': (.04, .05)})
    assert asdict(config)['appearance']['mine_design_weights'] == {'outline': 1}
    assert asdict(config)['appearance']['mine_stroke_width_range'] == (.04, .05)


def test_color_policy_overrides_are_recorded():
    config = GenerationConfig(appearance={'digit_color_mode_weights': {'monochrome': 1}})
    assert asdict(config)['appearance']['digit_color_mode_weights'] == {'monochrome': 1}


def test_symbol_color_policy_is_recorded():
    config = GenerationConfig(appearance={'exploded_color_mode_weights': {'custom': 1}})
    assert asdict(config)['appearance']['exploded_color_mode_weights'] == {'custom': 1}


def test_region_appearance_policy_is_recorded():
    config = GenerationConfig(appearance={'region_padding_mode_weights': {'custom': 1},
                                          'region_padding_scale_range': (.75, 1.25)})
    policy = asdict(config)['appearance']
    assert policy['region_padding_mode_weights'] == {'custom': 1}
    assert policy['region_padding_scale_range'] == (.75, 1.25)


def test_resolved_config_detaches_overrides_and_survives_json():
    zoom = {1.0: 1}
    capture = {'blur_choices': (0.,)}
    config = GenerationConfig(game_zoom=zoom, capture=capture)
    snapshot = asdict(config)
    assert snapshot['capture']['blur_choices'] == (0.,)
    assert 'brightness_range' in snapshot['capture']
    digest = canonical_fingerprint(snapshot)
    restored = GenerationConfig(**json.loads(json.dumps(snapshot)))
    assert canonical_fingerprint(asdict(restored)) == digest
    zoom[1.0] = 0
    capture['blur_choices'] = (1.,)
    snapshot['game_zoom'][1.0] = 0
    assert canonical_fingerprint(asdict(config)) == digest
