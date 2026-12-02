"""Symbol-color policies and their effective color dependencies."""
from copy import deepcopy
import random

import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.sampling.minesweeper import flag_color_sampling as flag
from synthetic_scenes.sampling.minesweeper import game_state_color_sampling as state
from synthetic_scenes.sampling.minesweeper import mine_color_sampling as mine
from synthetic_scenes.minesweeper.colors import relative_luminance
from synthetic_scenes.minesweeper.palette import BoardPalette


def test_default_policy_reuses_symbol_color_weights():
    policy = sampling.resolve_appearance_policy()
    assert policy['flag_color_mode_weights'] == flag.FLAG_COLOR_MODE_WEIGHTS
    assert policy['outline_flag_color_mode_weights'] == flag.OUTLINE_FLAG_COLOR_MODE_WEIGHTS
    assert policy['mine_color_mode_weights'] == mine.MINE_COLOR_MODE_WEIGHTS
    assert policy['question_mark_color_mode_weights'] == state.QUESTION_MARK_COLOR_MODE_WEIGHTS
    assert policy['exploded_color_mode_weights'] == state.EXPLODED_COLOR_MODE_WEIGHTS
    assert policy['wrong_flag_cross_color_mode_weights'] == state.WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS


def test_symbol_policies_use_seeded_rng_and_shared_perturbation():
    options = {'flag_color_mode_weights': {'monochrome': 1},
        'outline_flag_color_mode_weights': {'custom': 1}, 'mine_color_mode_weights': {'custom': 1},
        'question_mark_color_mode_weights': {'custom': 1}, 'exploded_color_mode_weights': {'custom': 1},
        'wrong_flag_cross_color_mode_weights': {'custom': 1}, 'color_perturbation': {'probability': 0.}}
    before = deepcopy(options)
    policy = sampling.resolve_appearance_policy(options)
    def draw(rng):
        perturb = policy['color_perturbation']
        normal = flag.sample_flag_colors('#ffffff', rng, mode_weights=policy['flag_color_mode_weights'],
            outline_mode_weights=policy['outline_flag_color_mode_weights'], perturbation=perturb)
        outline = flag.sample_flag_colors('#ffffff', rng, design='outline',
            mode_weights=policy['flag_color_mode_weights'],
            outline_mode_weights=policy['outline_flag_color_mode_weights'], perturbation=perturb)
        body = mine.sample_mine_color('#ffffff', rng, mode_weights=policy['mine_color_mode_weights'], perturbation=perturb)
        question = state.sample_question_mark_color('#ffffff', rng,
            mode_weights=policy['question_mark_color_mode_weights'], perturbation=perturb)
        explosion = state.sample_exploded_fill(body, rng, mode_weights=policy['exploded_color_mode_weights'],
            perturbation=perturb)
        cross = state.sample_wrong_flag_cross(rng, mode_weights=policy['wrong_flag_cross_color_mode_weights'],
            perturbation=perturb)
        return normal, outline, body, question, explosion, cross
    first, second = random.Random(12), random.Random(12)
    normal, outline, body, question, explosion, cross = draw(first)
    assert (normal, outline, body, question, explosion, cross) == draw(second)
    assert first.getstate() == second.getstate() and options == before
    assert normal['flag_fill'] == normal['flag_ink'] and set(outline) == {'flag_ink'}
    assert relative_luminance(body) <= .08 and relative_luminance(question) <= .08
    assert relative_luminance(explosion) >= .65


def test_symbol_dependencies_and_partial_overrides(monkeypatch):
    seen = {}
    def sample_flag(background, rng, **kwargs):
        seen['flag'] = (background, kwargs['design'])
        return {'flag_ink': '#222222'}
    def sample_mine(background, rng, **kwargs):
        pytest.fail('concrete mine body must not be resampled')
    def sample_explosion(body, rng, **kwargs):
        seen['explosion'] = body
        return '#eeeeee'
    def sample_question(background, rng, **kwargs):
        seen['question'] = background
        return '#111111'
    monkeypatch.setattr(sampling, 'sample_flag_colors', sample_flag)
    monkeypatch.setattr(sampling, 'sample_mine_color', sample_mine)
    monkeypatch.setattr(sampling, 'sample_exploded_fill', sample_explosion)
    monkeypatch.setattr(sampling, 'sample_question_mark_color', sample_question)
    monkeypatch.setattr(sampling, 'sample_wrong_flag_cross', lambda *args, **kwargs: '#ff0000')
    monkeypatch.setattr(sampling, 'sample_digit_palette', lambda *args, **kwargs: ('#000000',) * 8)
    fixed = {'covered': '#102030', 'revealed': '#abcdef', 'mine_body': '#334455'}
    overrides = {'palette_override': fixed, 'flag_design': 'outline'}
    policy = sampling.resolve_appearance_policy({'overrides': overrides})
    appearance = {'style': 'microsoft', 'theme': 'default', 'flag_design': 'classic'}
    result = sampling._colors(random.Random(3), appearance, overrides, policy)['palette_override']
    expected_flag = sampling.microsoft_palette(BoardPalette.model_validate(fixed))['flag_center']
    assert seen == {'flag': (expected_flag, 'outline'), 'explosion': '#334455', 'question': '#102030'}
    assert result['mine_body'] == '#334455' and result['flag_ink'] == '#222222'


def test_explicit_roles_are_not_resampled(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('explicit color was resampled')
    for name in ('sample_flag_colors', 'sample_mine_color', 'sample_exploded_fill',
                 'sample_question_mark_color', 'sample_wrong_flag_cross'):
        monkeypatch.setattr(sampling, name, unexpected)
    fixed = {'covered': '#ffffff', 'revealed': '#eeeeee', 'flag_fill': '#111111', 'flag_ink': '#222222',
             'mine_body': '#333333', 'question_mark': '#444444', 'exploded_fill': '#555555',
             'wrong_flag_cross': '#666666'}
    options = {'palette_override': fixed, 'digit_palette': ['#000000'] * 8}
    policy = sampling.resolve_appearance_policy({'overrides': options})
    result = sampling._colors(random.Random(4), {'style': 'flat', 'theme': 'default'}, options, policy)
    assert result['palette_override'] == fixed


@pytest.mark.parametrize('options', [
    {'flag_color_mode_weights': {'unknown': 1}}, {'outline_flag_color_mode_weights': {'custom': 0}},
    {'mine_color_mode_weights': {'custom': -1}}, {'question_mark_color_mode_weights': {'custom': True}},
    {'exploded_color_mode_weights': {'conventional': float('inf')}},
    {'wrong_flag_cross_color_mode_weights': {}},
])
def test_invalid_symbol_color_policy_rejected(options):
    with pytest.raises(ValueError):
        sampling.resolve_appearance_policy(options)
