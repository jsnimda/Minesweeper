"""Customization gate defaults and explicit branch selection."""
import pytest

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling


class GateRandom:
    def __init__(self, value):
        self.value = value

    def choices(self, population, weights, k):
        return [population[0]]

    def random(self):
        return self.value


def test_shared_default_and_other_gate_defaults():
    policy = sampling.resolve_appearance_policy()
    assert policy['custom_probability'] == 1.0
    assert policy['default_theme_probability'] == .65
    assert policy['independent_flag_probability'] == .5
    assert policy['independent_mine_probability'] == .5
    assert sampling.DEFAULT_POLICY['custom_probability'] == 1.0


@pytest.mark.parametrize('probability,draw,customized', [
    (0., 0., False), (.4, .399, True), (.4, .4, False), (1., .999, True),
])
def test_customization_gate_and_builtin_branch(monkeypatch, probability, draw, customized):
    calls = []
    monkeypatch.setattr(sampling, '_family_weights', lambda family: (False, True))
    monkeypatch.setattr(sampling, '_surface', lambda *args: calls.append('surface') or {'flat_border_ratio': .1})
    monkeypatch.setattr(sampling, '_font', lambda *args: calls.append('font') or {})
    monkeypatch.setattr(sampling, '_symbol', lambda rng, policy, name: calls.append(name) or {})
    options = {'board_style_weights': {'flat': 1}, 'custom_probability': probability,
               'colors_enabled': False, 'region_background_enabled': False,
               'region_padding_enabled': False, 'overrides': {'font_scale': .7}}
    policy = sampling.resolve_appearance_policy(options)
    result = sampling.sample_appearance(GateRandom(draw), policy, split='train', cell_size=24)
    assert policy['custom_probability'] == probability
    assert result['style'] == 'flat' and result['font_scale'] == .7
    assert ('flat_border_ratio' in result) is customized
    assert calls == (['surface', 'font', 'flag', 'mine'] if customized else [])


def test_default_gate_selects_customization(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, '_surface', lambda *args: calls.append('surface') or {})
    monkeypatch.setattr(sampling, '_font', lambda *args: {})
    monkeypatch.setattr(sampling, '_symbol', lambda *args: {})
    policy = sampling.resolve_appearance_policy({'board_style_weights': {'flat': 1},
        'colors_enabled': False, 'region_background_enabled': False, 'region_padding_enabled': False})
    sampling.sample_appearance(GateRandom(.999), policy, split='train', cell_size=24)
    assert calls == ['surface']
