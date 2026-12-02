"""Deterministic checks for independent and shared color perturbation."""

from random import Random
import re

from synthetic_scenes.sampling.minesweeper.color_perturbation import (
    _apply_perturbation, perturb_color, perturb_palette,
)


class ControlledRandom(Random):
    def __init__(self, decision, parameters=()):
        super().__init__(0)
        self.decision = decision
        self.parameters = iter(parameters)
        self.decisions = 0
        self.uniform_calls = 0

    def random(self):
        self.decisions += 1
        return self.decision

    def uniform(self, a, b):
        self.uniform_calls += 1
        value = next(self.parameters)
        assert a <= value <= b
        return value


def test_disabled_preserves_original_values():
    rng = ControlledRandom(0.5)
    assert perturb_color('#ABCDEF', rng) == '#ABCDEF'
    colors = ['#ABCDEF', '#123456']
    assert perturb_palette(colors, rng) == tuple(colors)
    assert rng.decisions == 2
    assert rng.uniform_calls == 0


def test_seeded_results_and_valid_outputs():
    first, second = Random(42), Random(42)
    colors = ('#ab3456', '#777777', '#ffffff')
    for _ in range(20):
        assert perturb_color(colors[0], first) == perturb_color(colors[0], second)
        result = perturb_palette(colors, first)
        assert result == perturb_palette(colors, second)
        assert all(re.fullmatch(r'#[0-9a-f]{6}', color) for color in result)


def test_wrapping_and_clamping():
    assert _apply_perturbation('#ff0000', -20, 1, 0) == _apply_perturbation('#ff0000', 340, 1, 0)
    assert _apply_perturbation('#ff0000', 20, 1, 0) == _apply_perturbation('#ff0000', -340, 1, 0)
    assert _apply_perturbation('#ff0000', 0, 1.2, 0) == '#ff0000'
    assert _apply_perturbation('#ff0000', 0, -1, 0) == '#808080'
    assert _apply_perturbation('#123456', 0, 1, -1) == '#000000'
    assert _apply_perturbation('#123456', 0, 1, 1) == '#ffffff'


def test_achromatic_colors_remain_achromatic():
    for color in ('#000000', '#777777', '#ffffff'):
        result = _apply_perturbation(color, 20, 1.2, 0.05)
        assert result[1:3] == result[3:5] == result[5:7]


def test_palette_uses_one_parameter_set_and_preserves_input():
    colors = ['#123456', '#abcdef', '#123456']
    original = colors.copy()
    parameters = (15, 1.1, -0.03)
    rng = ControlledRandom(0.1, parameters)
    result = perturb_palette(colors, rng)
    assert result == tuple(_apply_perturbation(color, *parameters) for color in original)
    assert result[0] == result[2]
    assert len(result) == len(colors)
    assert colors == original
    assert rng.decisions == 1
    assert rng.uniform_calls == 3


def test_single_color_uses_sampled_parameters_once():
    parameters = (-10, 0.9, 0.02)
    rng = ControlledRandom(0.1, parameters)
    assert perturb_color('#345678', rng) == _apply_perturbation('#345678', *parameters)
    assert rng.decisions == 1
    assert rng.uniform_calls == 3
