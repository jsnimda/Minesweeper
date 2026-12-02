"""Primary and digit color policy resolution and their shared dependency."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.sampling.minesweeper import color_perturbation, color_sampling, digit_color_sampling
from synthetic_scenes.minesweeper.digit_palettes import builtin_digit_palette


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def test_default_policy_uses_existing_weights_and_perturbation():
    policy = sampling.resolve_appearance_policy()
    assert policy['board_color_mode_weights'] == color_sampling.COLOR_MODE_WEIGHTS
    assert policy['board_color_theme_weights'] == color_sampling.COLOR_THEME_WEIGHTS
    assert policy['digit_color_mode_weights'] == digit_color_sampling.DIGIT_COLOR_MODE_WEIGHTS
    assert policy['conventional_digit_source_weights'] == digit_color_sampling.CONVENTIONAL_DIGIT_SOURCE_WEIGHTS
    assert policy['color_perturbation'] == color_perturbation.DEFAULT_PERTURBATION_POLICY


@pytest.mark.parametrize('style', STYLES)
def test_builtin_surface_still_samples_digits(style, monkeypatch):
    calls = []
    def digits(revealed, rng, **options):
        calls.append((revealed, options))
        return ('#123456',) * 8
    monkeypatch.setattr(sampling, 'sample_digit_palette', digits)
    policy = sampling.resolve_appearance_policy({'board_color_mode_weights': {'default': 1}})
    appearance = {'style': style, 'theme': sampling.THEMES[style][0]}
    result = sampling._colors(random.Random(1), appearance, {}, policy)
    assert 'covered' not in result['palette_override'] and 'revealed' not in result['palette_override']
    assert result['digit_palette'] == ('#123456',) * 8
    assert calls[0][0] == sampling._builtin_revealed(style, appearance['theme'])
    assert calls[0][1]['style'] == style


@pytest.mark.parametrize('theme', ['default', 'blue', 'green', 'warm'])
def test_builtin_classic_revealed_tracks_theme(theme):
    assert sampling._builtin_revealed('classic', theme) == sampling.classic.THEMES[theme][0]


def test_concrete_revealed_color_drives_digits_and_overrides_are_preserved(monkeypatch):
    seen = []
    monkeypatch.setattr(sampling, 'sample_digit_palette',
                        lambda revealed, rng, **kwargs: seen.append(revealed) or ('#ffffff',) * 8)
    monkeypatch.setattr(sampling, 'sample_flag_colors', lambda *args, **kwargs: {})
    monkeypatch.setattr(sampling, 'sample_mine_color', lambda *args: '#121212')
    monkeypatch.setattr(sampling, 'sample_exploded_fill', lambda *args, **kwargs: '#343434')
    monkeypatch.setattr(sampling, 'sample_wrong_flag_cross', lambda *args, **kwargs: '#565656')
    monkeypatch.setattr(sampling, 'sample_question_mark_color', lambda *args, **kwargs: '#787878')
    override = {'palette_override': {'covered': '#abcdef', 'revealed': '#102030', 'mine_body': '#334455'}}
    before = deepcopy(override)
    policy = sampling.resolve_appearance_policy({'overrides': override})
    result = sampling._colors(random.Random(4), {'style': 'flat', 'theme': 'default'}, override, policy)
    assert seen == ['#102030'] and result['palette_override']['mine_body'] == '#334455'
    assert result['digit_palette'] == ('#ffffff',) * 8 and override == before


@pytest.mark.parametrize('explicit', [None, ['#112233'] * 8])
def test_explicit_digit_override_takes_precedence(explicit, monkeypatch):
    monkeypatch.setattr(sampling, 'sample_digit_palette', lambda *args, **kwargs: pytest.fail('unexpected sampling'))
    options = {'board_color_mode_weights': {'default': 1}, 'overrides': {'digit_palette': explicit}}
    policy = sampling.resolve_appearance_policy(options)
    result = sampling._colors(random.Random(4), {'style': 'google', 'theme': 'default'}, options['overrides'], policy)
    assert 'digit_palette' not in result


def test_color_policy_overrides_and_seeded_sampling_are_detached():
    options = {'board_color_mode_weights': {'predefined': 1}, 'board_color_theme_weights': {'dark': 1},
        'digit_color_mode_weights': {'monochrome': 1}, 'conventional_digit_source_weights': {'shared': 1},
        'color_perturbation': {'probability': 0., 'hue_offset_range': (0., 0.)}}
    before = deepcopy(options)
    policy = sampling.resolve_appearance_policy(options)
    first, second = random.Random(42), random.Random(42)
    def draw(rng):
        board = color_sampling.sample_surface_palette(rng, mode_weights=policy['board_color_mode_weights'],
            theme_weights=policy['board_color_theme_weights'], perturbation=policy['color_perturbation'])
        digits = digit_color_sampling.sample_digit_palette(board.revealed, rng, style='classic',
            mode_weights=policy['digit_color_mode_weights'], source_weights=policy['conventional_digit_source_weights'],
            perturbation=policy['color_perturbation'])
        return board, digits
    board, digits = draw(first)
    assert (board, digits) == draw(second) and first.getstate() == second.getstate()
    assert (board.covered, board.revealed) in color_sampling.SURFACE_PALETTES_BY_THEME['dark']
    assert len(set(digits)) == 1 and options == before
    assert policy['color_perturbation']['saturation_multiplier_range'] == (.8, 1.2)


def test_perturbation_override_applies_shared_parameters():
    options = {'probability': 1., 'hue_offset_range': (10., 10.),
               'saturation_multiplier_range': (.9, .9), 'lightness_offset_range': (.02, .02)}
    policy = color_perturbation.resolve_perturbation_policy(options)
    colors = ('#123456', '#abcdef')
    expected = tuple(color_perturbation._apply_perturbation(color, 10., .9, .02) for color in colors)
    assert color_perturbation.perturb_palette(colors, random.Random(2), policy=policy) == expected


def test_all_five_builtin_digit_palettes_are_unchanged():
    assert builtin_digit_palette('classic') is builtin_digit_palette('windows7')
    assert len({builtin_digit_palette(style) for style in STYLES}) == 5


@pytest.mark.parametrize('options', [
    {'board_color_mode_weights': {'unknown': 1}}, {'board_color_theme_weights': {'dark': 0}},
    {'digit_color_mode_weights': {'monochrome': True}}, {'conventional_digit_source_weights': {'bad': 1}},
    {'color_perturbation': {'probability': float('nan')}},
    {'color_perturbation': {'saturation_multiplier_range': (-1., 1.)}},
    {'color_perturbation': {'hue_offset_range': (2., 1.)}},
    {'color_perturbation': {'lightness_offset_range': (0., float('inf'))}},
    {'color_perturbation': {'unknown': 1}},
])
def test_invalid_color_policies(options):
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy(options)
