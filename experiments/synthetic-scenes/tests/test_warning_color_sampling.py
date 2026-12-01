"""Simplified warning colors use one source and no compatibility search."""
from random import Random
import re

import pytest

from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
from synthetic_scenes.minesweeper.color_sampling import limit_foreground_luminance


class FixedRandom:
    def __init__(self, mode, index=0):
        self.mode, self.index = mode, index
        self.choice_calls = []
        self.mode_calls = 0
    def choices(self, population, weights=None, *, k=1):
        self.mode_calls += 1
        assert tuple(weights) == (.7, .3)
        return [self.mode]
    def choice(self, population):
        self.choice_calls.append(population)
        return population[self.index]
    def random(self):
        return .9


def test_exact_warning_inventories_and_weights():
    assert sampling.EXPLODED_COLOR_MODE_WEIGHTS == {'conventional': .7, 'custom': .3}
    assert sampling.WRONG_FLAG_CROSS_COLOR_MODE_WEIGHTS == {'conventional': .7, 'custom': .3}
    assert sampling.DARK_CONVENTIONAL_EXPLODED_COLORS == ('#982b35', '#a32626', '#b83232')
    assert sampling.LIGHT_CONVENTIONAL_EXPLODED_COLORS == ('#f8b4b4', '#f5a6a6', '#ffc0c0')
    assert sampling.DARK_CUSTOM_EXPLODED_COLORS == ('#a34a19', '#805919', '#65338b', '#174d95')
    assert sampling.LIGHT_CUSTOM_EXPLODED_COLORS == ('#ffc49b', '#f5d678', '#c6b5f0', '#a9d2fa')
    assert sampling.CONVENTIONAL_WRONG_FLAG_CROSS_COLORS == ('#ee2222', '#e53935', '#d32f2f', '#ff4040')
    assert sampling.CUSTOM_WRONG_FLAG_CROSS_COLORS == ('#e67e22', '#d9a520', '#c65b70', '#a273c6', '#448aca', '#86b94b', '#cd8053', '#d94f9a')


@pytest.mark.parametrize('body,mode,group,colors', [
    ('#000000', 'conventional', 'light', sampling.LIGHT_CONVENTIONAL_EXPLODED_COLORS),
    ('#ffffff', 'conventional', 'dark', sampling.DARK_CONVENTIONAL_EXPLODED_COLORS),
    ('#000000', 'custom', 'light', sampling.LIGHT_CUSTOM_EXPLODED_COLORS),
    ('#ffffff', 'custom', 'dark', sampling.DARK_CUSTOM_EXPLODED_COLORS),
])
def test_explosion_uniform_source_and_limiting_when_unperturbed(body, mode, group, colors):
    for i, source in enumerate(colors):
        rng = FixedRandom(mode, i)
        assert sampling.sample_exploded_fill(body, rng) == limit_foreground_luminance(source, group)
        assert rng.choice_calls == [colors] and rng.mode_calls == 1


def test_explosion_threshold_boundary(monkeypatch):
    from synthetic_scenes.minesweeper import color_sampling
    for y, expected in ((.249999, sampling.LIGHT_CUSTOM_EXPLODED_COLORS),
                        (.25, sampling.DARK_CUSTOM_EXPLODED_COLORS),
                        (.250001, sampling.DARK_CUSTOM_EXPLODED_COLORS)):
        with monkeypatch.context() as patch:
            patch.setattr(color_sampling, 'relative_luminance', lambda color: y)
            patch.setattr(sampling, 'limit_foreground_luminance', lambda color, group: color)
            rng = FixedRandom('custom')
            sampling.sample_exploded_fill('#123456', rng)
            assert rng.choice_calls == [expected]


def test_explosion_perturbs_then_limits(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append(color) or '#000000')
    assert sampling.sample_exploded_fill('#000000', FixedRandom('conventional')) == limit_foreground_luminance('#000000', 'light')
    assert calls == [sampling.LIGHT_CONVENTIONAL_EXPLODED_COLORS[0]]


@pytest.mark.parametrize('mode,colors', [('conventional', sampling.CONVENTIONAL_WRONG_FLAG_CROSS_COLORS),
                                        ('custom', sampling.CUSTOM_WRONG_FLAG_CROSS_COLORS)])
def test_cross_selects_uniform_source_without_limiting(mode, colors, monkeypatch):
    def fail(*args):
        pytest.fail('cross must not be luminance limited')
    monkeypatch.setattr(sampling, 'limit_foreground_luminance', fail)
    for index, color in enumerate(colors):
        rng = FixedRandom(mode, index)
        assert sampling.sample_wrong_flag_cross(rng) == color
        assert rng.choice_calls == [colors] and rng.mode_calls == 1


def test_cross_uses_single_perturbation(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append((color, rng)) or '#123456')
    rng = FixedRandom('custom')
    assert sampling.sample_wrong_flag_cross(rng) == '#123456'
    assert calls == [(sampling.CUSTOM_WRONG_FLAG_CROSS_COLORS[0], rng)]


def test_seeded_warnings_are_reproducible_and_valid():
    first, second = Random(17), Random(17)
    for body in ('#000000', '#ffffff', '#898989'):
        for _ in range(20):
            fill = sampling.sample_exploded_fill(body, first)
            assert fill == sampling.sample_exploded_fill(body, second)
            cross = sampling.sample_wrong_flag_cross(first)
            assert cross == sampling.sample_wrong_flag_cross(second)
            assert re.fullmatch(r'#[0-9a-f]{6}', fill) and re.fullmatch(r'#[0-9a-f]{6}', cross)
