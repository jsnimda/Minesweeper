"""Dataset configuration identity and legacy fingerprint compatibility."""
from hashlib import sha256
import json

from cell_recognition.dataset.sampling_config import LegacySamplingConfig, SamplingConfig
from cell_recognition.dataset.schema import config_fingerprint
from synthetic_scenes.provenance import canonical_fingerprint


def test_shared_appearance_customization_default_and_override():
    assert SamplingConfig().appearance['custom_probability'] == 1.0
    assert SamplingConfig(appearance={'custom_probability': .5}).appearance['custom_probability'] == .5


def test_surface_overrides_are_recorded_in_effective_policy():
    options = {'board_style_weights': {'classic': 1}, 'classic_revealed_border_weights': {'bottom_right': 1},
               'overrides': {'classic_bevel_ratio': .15}}
    config = SamplingConfig(appearance=options)
    saved = config.to_dict()['appearance']
    assert saved['board_style_weights'] == {'classic': 1}
    assert saved['classic_revealed_border_weights'] == {'bottom_right': 1}
    assert saved['overrides']['classic_bevel_ratio'] == .15
    options['overrides']['classic_bevel_ratio'] = .2
    assert config.appearance['overrides']['classic_bevel_ratio'] == .15


def test_font_pool_overrides_are_recorded_in_effective_policy():
    config = SamplingConfig(appearance={'font_category_weights': {'sans_serif': 1},
        'font_pool_weights': {'validation': {'validation': 1}}})
    assert config.to_dict()['appearance']['font_pool_weights']['validation'] == {'validation': 1}


def test_symbol_policy_overrides_are_recorded():
    config = SamplingConfig(appearance={'flag_base_weights': {'stepped': 1},
        'independent_flag_probability': .75})
    assert config.to_dict()['appearance']['flag_base_weights'] == {'stepped': 1}
    assert config.to_dict()['appearance']['independent_flag_probability'] == .75


def test_color_policy_overrides_are_recorded():
    config = SamplingConfig(appearance={'conventional_digit_source_weights': {'shared': 1}})
    assert config.to_dict()['appearance']['conventional_digit_source_weights'] == {'shared': 1}


def test_symbol_color_policy_is_recorded():
    config = SamplingConfig(appearance={'question_mark_color_mode_weights': {'custom': 1}})
    assert config.to_dict()['appearance']['question_mark_color_mode_weights'] == {'custom': 1}


def test_region_appearance_policy_is_recorded():
    config = SamplingConfig(appearance={'region_background_brightness_weights': {'rounded': {'medium': 1}}})
    assert config.to_dict()['appearance']['region_background_brightness_weights']['rounded'] == {'medium': 1}


def test_current_configuration_is_detached_and_round_trips():
    weights = {'beginner': .20, 'intermediate': .20, 'expert': .20,
               'random_small': .15, 'random_medium': .20, 'random_large': .05}
    overrides = {'board_style_weights': {'classic': 1}}
    config = SamplingConfig(board_weights=weights, appearance=overrides)
    snapshot = config.to_dict()
    digest = config_fingerprint(config)
    assert digest == canonical_fingerprint(snapshot)
    restored = SamplingConfig.from_dict(json.loads(json.dumps(snapshot)))
    assert config_fingerprint(restored) == digest
    weights['beginner'] = 0
    overrides['board_style_weights']['classic'] = 0
    snapshot['board_weights']['expert'] = 0
    assert config_fingerprint(config) == digest


def test_legacy_fingerprints_preserve_original_json_encoding():
    original = LegacySamplingConfig(appearance_weights={'faithful': .5, 'moderate': .5, 'strong': 0})
    snapshot = original.to_dict()
    del snapshot['strong_palette']
    payload = json.dumps(snapshot, sort_keys=True, separators=(',', ':'), allow_nan=False)
    expected = sha256(payload.encode('utf-8')).hexdigest()
    restored = LegacySamplingConfig.from_dict(json.loads(json.dumps(snapshot)))
    assert config_fingerprint(restored) == expected
    assert 'strong_palette' not in restored.to_dict()
