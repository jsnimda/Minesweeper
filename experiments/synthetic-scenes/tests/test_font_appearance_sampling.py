"""Font policy overrides, split isolation, and supported face selection."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.sampling.minesweeper import font_sampling as font
from synthetic_scenes.minesweeper import fonts


@pytest.fixture(autouse=True)
def mock_font_download(monkeypatch):
    monkeypatch.setattr(sampling.google_fonts, 'download', lambda: None)


def test_defaults_and_detached_split_overrides():
    options = {'font_pool_weights': {'validation': {'training': 0, 'validation': 2}},
               'font_category_weights': {'sans_serif': 1}, 'font_bold_probability': .8}
    before = deepcopy(options)
    policy = sampling.resolve_appearance_policy(options)
    assert policy['font_pool_weights']['training'] == font.FONT_POOL_WEIGHTS['training']
    assert policy['font_pool_weights']['validation'] == {'training': 0, 'validation': 2}
    assert policy['font_pool_weights']['test'] == font.FONT_POOL_WEIGHTS['test']
    assert policy['font_category_weights'] == {'sans_serif': 1}
    options['font_pool_weights']['validation']['validation'] = 0
    assert policy['font_pool_weights']['validation']['validation'] == 2
    assert before['font_bold_probability'] == .8


@pytest.mark.parametrize('options', [
    {'font_pool_weights': {'training': {'test': 1}}},
    {'font_pool_weights': {'validation': {'test': 1}}},
    {'font_pool_weights': {'test': {'validation': 1}}},
    {'font_pool_weights': {'validation': {'training': 0, 'validation': 0}}},
    {'font_pool_weights': {'extra': {'training': 1}}},
    {'font_pool_weights': {'validation': {'validation': 1}}},  # No handwriting in validation.
    {'font_category_weights': {'invalid': 1}}, {'font_bold_probability': True},
    {'font_scale_range': (.2, .8)}, {'font_sx_range': (0., 1.)},
    {'overrides': {'font_sx': 0.}}, {'overrides': {'font_dx': float('nan')}},
])
def test_invalid_or_leaking_font_policies_are_rejected(options):
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy(options)


@pytest.mark.parametrize('split,allowed', [
    ('train', {'training'}), ('val', {'training', 'validation'}), ('test', {'training', 'test'}),
])
def test_prepared_faces_and_provenance_follow_enabled_pools(split, allowed, monkeypatch, tmp_path):
    monkeypatch.setattr(sampling, '_family_weights', lambda family: (False, True))
    monkeypatch.setattr(sampling, 'local_font_path', lambda family: tmp_path)
    policy = sampling.resolve_appearance_policy({'font_category_weights': {'sans_serif': 1}})
    result = sampling.prepare_fonts(policy, [split])
    expected = {name for pool in allowed for name in FONT_FAMILIES[pool]['sans_serif']}
    assert set(result['supported_bold']) == expected
    assert result['split_pools'] == policy['font_pool_weights']
    assert result['builtin_font'] is None


@pytest.mark.parametrize('options', [
    {'font_category_weights': {'sans_serif': 1}},
    {'custom_probability': 0., 'overrides': {'font_family': 'Arimo'}},
])
def test_download_precedes_face_validation_and_inventory(options, monkeypatch, tmp_path):
    events = []
    font_file = tmp_path / 'regular.ttf'
    font_file.write_bytes(b'font data')
    monkeypatch.setattr(sampling.google_fonts, 'download', lambda: events.append('download'))
    def validate(family):
        events.append('validate')
        return (False, True)
    monkeypatch.setattr(sampling, '_family_weights', validate)
    monkeypatch.setattr(sampling, 'local_font_path', lambda family: tmp_path)
    policy = sampling.resolve_appearance_policy(options)
    result = sampling.prepare_fonts(policy, ['train', 'val'])
    assert events[0] == 'download'
    assert events.count('download') == 1
    assert 'validate' in events
    assert result['inventory']['status'] == 'available'
    assert all(category['identifiers'] == ['regular.ttf']
               for category in result['inventory']['categories'].values())


@pytest.mark.parametrize('options,splits', [
    ({}, []),
    ({'custom_probability': 0.}, ['train']),
])
def test_no_download_when_local_fonts_are_unnecessary(options, splits, monkeypatch):
    calls = []
    monkeypatch.setattr(sampling.google_fonts, 'download', lambda: calls.append('download'))
    monkeypatch.setattr(sampling, 'require_builtin_font', lambda bold: None)
    result = sampling.prepare_fonts(sampling.resolve_appearance_policy(options), splits)
    assert calls == []
    assert result['supported_bold'] == {}
    assert result['inventory'] == {'status': 'not_applicable'}


def test_download_failure_propagates_before_validation(monkeypatch):
    def fail():
        raise OSError('download failed')
    def validate(family):
        pytest.fail('font validation ran after download failure')
    monkeypatch.setattr(sampling.google_fonts, 'download', fail)
    monkeypatch.setattr(sampling, '_family_weights', validate)
    with pytest.raises(OSError, match='download failed'):
        sampling.prepare_fonts(sampling.resolve_appearance_policy(), ['train'])


@pytest.mark.parametrize('split,family', [('train', 'Roboto'), ('train', 'Inter'),
                                          ('val', 'Inter'), ('test', 'Roboto')])
def test_forced_held_out_family_is_rejected(split, family, monkeypatch, tmp_path):
    monkeypatch.setattr(sampling, '_family_weights', lambda name: (False, True))
    monkeypatch.setattr(sampling, 'local_font_path', lambda name: tmp_path)
    policy = sampling.resolve_appearance_policy({'overrides': {'font_family': family}})
    with pytest.raises(ValueError, match='outside'):
        sampling.prepare_fonts(policy, [split])
    with pytest.raises(ValueError, match='outside'):
        sampling.sample_appearance(random.Random(1), policy, split=split, cell_size=24)


def test_sampling_uses_supported_weights_and_transform_overrides():
    policy = sampling.resolve_appearance_policy({'font_category_weights': {'sans_serif': 1},
        'font_bold_probability': 1., 'font_scale_range': (.7, .7),
        'font_distortion_probability': 1., 'font_sx_range': (.9, .9), 'font_sy_range': (1.1, 1.1),
        'font_displacement_probability': 1., 'font_dx_range': (.02, .02), 'font_dy_range': (-.03, -.03)})
    faces = {family: (False,) for family in FONT_FAMILIES['training']['sans_serif']}
    first, second = random.Random(12), random.Random(12)
    result = sampling._font(first, policy, 'train', faces)
    assert result == sampling._font(second, policy, 'train', faces)
    assert result['font_family'] in faces and result['bold'] is False
    assert (result['font_scale'], result['font_sx'], result['font_sy'], result['font_dx'], result['font_dy']) == (
        .7, .9, 1.1, .02, -.03)
    assert first.getstate() == second.getstate()


def test_forced_unsupported_weight_is_not_silently_replaced(monkeypatch, tmp_path):
    policy = sampling.resolve_appearance_policy({'overrides': {'font_family': 'Arimo', 'bold': True}})
    monkeypatch.setattr(sampling, '_family_weights', lambda name: (False,))
    monkeypatch.setattr(sampling, 'local_font_path', lambda name: tmp_path)
    with pytest.raises(ValueError, match='weight'):
        sampling.prepare_fonts(policy, ['train'])
    with pytest.raises(ValueError, match='weight'):
        sampling._font(random.Random(3), policy, 'train', {'Arimo': (False,)})


def test_concrete_font_values_and_bold_override_are_applied(monkeypatch):
    monkeypatch.setattr(sampling, '_surface', lambda *args: {})
    monkeypatch.setattr(sampling, '_symbol', lambda *args: {})
    policy = sampling.resolve_appearance_policy({'board_style_weights': {'flat': 1},
        'colors_enabled': False, 'region_background_enabled': False, 'region_padding_enabled': False,
        'overrides': {'font_family': 'Arimo', 'bold': False, 'font_scale': .75,
                      'font_sx': 1.1, 'font_sy': .9, 'font_dx': .04, 'font_dy': -.02}})
    result = sampling.sample_appearance(random.Random(5), policy, split='train', cell_size=24,
                                        faces={'Arimo': (False, True)})
    for key, value in policy['overrides'].items():
        assert result[key] == value


def test_builtin_branch_checks_and_records_renderer_default(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, 'require_builtin_font', lambda bold: calls.append(bold))
    policy = sampling.resolve_appearance_policy({'custom_probability': 0., 'board_style_weights': {'flat': 1}})
    provenance = sampling.prepare_fonts(policy, ['train'])
    result = sampling.sample_appearance(random.Random(3), policy, split='train', cell_size=24)
    assert calls == [True, True]
    assert provenance['builtin_font'] == {'family': 'Arial', 'bold': True, 'resolution': 'verified system face'}
    assert 'font_family' not in result and 'bold' not in result


def test_builtin_branch_concrete_font_requires_actual_default_bold(monkeypatch, tmp_path):
    policy = sampling.resolve_appearance_policy({'custom_probability': 0.,
        'overrides': {'font_family': 'Arimo'}})
    monkeypatch.setattr(sampling, '_family_weights', lambda name: (False,))
    monkeypatch.setattr(sampling, 'local_font_path', lambda name: tmp_path)
    with pytest.raises(ValueError, match='weight'):
        sampling.prepare_fonts(policy, ['train'])
    with pytest.raises(ValueError, match='weight'):
        sampling.sample_appearance(random.Random(3), policy, split='train', cell_size=24, faces={'Arimo': (False,)})


def test_system_fallback_or_wrong_weight_is_rejected(monkeypatch):
    class Face:
        def __init__(self, family): self.family = family
        def getFamilyName(self): return self.family
    fonts.require_builtin_font.cache_clear()
    monkeypatch.setattr(fonts, 'typeface_for', lambda *args: Face('Substitute'))
    with pytest.raises(ValueError, match='substitution'):
        fonts.require_builtin_font(True)
    monkeypatch.setattr(fonts, 'typeface_for', lambda *args: Face('Arial'))
    monkeypatch.setattr(fonts, 'resolved_weight', lambda face: 400)
    with pytest.raises(ValueError, match='substitution'):
        fonts.require_builtin_font(True)
    assert fonts.require_builtin_font(False).getFamilyName() == 'Arial'
    fonts.require_builtin_font.cache_clear()
