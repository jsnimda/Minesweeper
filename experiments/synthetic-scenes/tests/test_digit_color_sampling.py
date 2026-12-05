"""Tests for inventory-based digit sampling."""

from random import Random
import re

import pytest

from synthetic_scenes.minesweeper.colors import foreground_colors, limit_foreground_luminance
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS
from synthetic_scenes.sampling.minesweeper.digit_color_sampling import (
    DIGIT_COLOR_MODE_WEIGHTS, DARK_CONVENTIONAL_DIGIT_PALETTES, LIGHT_CONVENTIONAL_DIGIT_PALETTES,
    sample_digit_palette,
    sample_conventional_digit_palette, sample_monochrome_digit_palette, sample_multicolor_digit_palette,
)
from synthetic_scenes.minesweeper.defaults import NATIVE_DIGIT_PALETTES


def test_foreground_selection_uses_relative_luminance(monkeypatch):
    from synthetic_scenes.minesweeper import colors as color_sampling
    assert color_sampling.FOREGROUND_BACKGROUND_LUMINANCE_THRESHOLD == 0.25
    assert foreground_colors('#000000') is LIGHT_COLORS
    assert foreground_colors('#ffffff') is DARK_COLORS
    # Both colors have HLS lightness 0.5 but different relative luminance.
    assert foreground_colors('#0000ff') is LIGHT_COLORS
    assert foreground_colors('#00ff00') is DARK_COLORS
    with pytest.raises(ValueError):
        foreground_colors('#bad')
    for luminance, expected in ((0.249999, LIGHT_COLORS), (0.25, DARK_COLORS), (0.250001, DARK_COLORS)):
        monkeypatch.setattr(color_sampling, 'relative_luminance', lambda color: luminance)
        assert foreground_colors('#123456') is expected


def test_curated_palettes_and_renderer_defaults():
    assert DIGIT_COLOR_MODE_WEIGHTS == {'conventional': .4, 'monochrome': .3, 'multicolor': .3}
    assert NATIVE_DIGIT_PALETTES["classic"] == ('#0000ff', '#008000', '#ff0000', '#000080', '#800000', '#008080', '#000000', '#808080')
    assert NATIVE_DIGIT_PALETTES["windows7"] == (
        "#4356a0", "#24651b", "#b02020", "#000080",
        "#800000", "#008080", "#000000", "#808080",
    )
    assert NATIVE_DIGIT_PALETTES["microsoft"] == ('#009db8', '#698323', '#b82759', '#2858a9', '#9e352b', '#007e80', '#303030', '#777777')
    assert NATIVE_DIGIT_PALETTES["google"] == ('#1976d2', '#388e3c', '#d32f2f', '#7b1fa2', '#ff8f00', '#00838f', '#424242', '#616161')
    assert NATIVE_DIGIT_PALETTES["flat"] == ("#245bb5", "#287d3c", "#c43131", "#59419b", "#98461e", "#187b81", "#252525", "#626262")
    assert NATIVE_DIGIT_PALETTES["rounded"] == ("#4275b8", "#45945c", "#d95555", "#8060ad", "#c17c38", "#32949b", "#40566b", "#788898")
    for group in (DARK_CONVENTIONAL_DIGIT_PALETTES, LIGHT_CONVENTIONAL_DIGIT_PALETTES):
        assert len(group) == 3 and len(set(group)) == 3
        assert all(len(palette) == 8 for palette in group)
        assert all(re.fullmatch(r'#[0-9a-f]{6}', color) for palette in group for color in palette)


class ControlledRandom:
    def __init__(self, index=0, mode='conventional'):
        self.index, self.mode = index, mode
        self.choices_seen = []
        self.sample_calls = []
    def choices(self, population, weights=None, *, k=1):
        self.choices_seen.append((tuple(population), tuple(weights)))
        return [self.mode]
    def choice(self, population):
        self.choice_population = population
        return population[self.index]
    def sample(self, population, count):
        self.sample_calls.append((population, count))
        return list(population[:count])


@pytest.mark.parametrize('background,group', [('#ffffff', DARK_CONVENTIONAL_DIGIT_PALETTES), ('#000000', LIGHT_CONVENTIONAL_DIGIT_PALETTES)])
def test_conventional_uniform_source_and_single_shared_perturbation(monkeypatch, background, group):
    from synthetic_scenes.sampling.minesweeper import digit_color_sampling as sampling
    calls = []
    def perturb(palette, rng):
        calls.append((palette, rng))
        return tuple(reversed(palette))
    monkeypatch.setattr(sampling, 'perturb_palette', perturb)
    for index, source in enumerate(group):
        rng = ControlledRandom(index)
        brightness = 'light' if background == '#000000' else 'dark'
        expected = tuple(limit_foreground_luminance(color, brightness) for color in reversed(source))
        assert sample_conventional_digit_palette(background, rng) == expected
        assert rng.choice_population is group and calls[-1] == (source, rng)
    assert len(calls) == 3


def test_monochrome_one_choice_one_perturbation(monkeypatch):
    from synthetic_scenes.sampling.minesweeper import digit_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append(color) or '#123456')
    rng = ControlledRandom(2)
    assert sample_monochrome_digit_palette('#ffffff', rng) == (limit_foreground_luminance('#123456', 'dark'),) * 8
    assert rng.choice_population is DARK_COLORS and calls == [DARK_COLORS[2]]


def test_multicolor_distinct_sources_independent_perturbation_no_retry(monkeypatch):
    from synthetic_scenes.sampling.minesweeper import digit_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append(color) or '#123456')
    rng = ControlledRandom()
    assert sample_multicolor_digit_palette('#000000', rng) == (limit_foreground_luminance('#123456', 'light'),) * 8
    assert rng.sample_calls == [(LIGHT_COLORS, 8)]
    assert calls == list(LIGHT_COLORS[:8]) and len(set(calls)) == 8


@pytest.mark.parametrize('background', ['#ffffff', '#000000'])
def test_seeded_reproducibility_and_valid_output(background):
    first, second = Random(42), Random(42)
    for _ in range(20):
        palette = sample_digit_palette(background, first)
        assert palette == sample_digit_palette(background, second)
        assert isinstance(palette, tuple) and len(palette) == 8
        assert all(re.fullmatch(r'#[0-9a-f]{6}', color) for color in palette)


@pytest.mark.parametrize('mode,name', [('conventional', 'sample_conventional_digit_palette'),
                                       ('monochrome', 'sample_monochrome_digit_palette'),
                                       ('multicolor', 'sample_multicolor_digit_palette')])
def test_mode_dispatch_once(monkeypatch, mode, name):
    from synthetic_scenes.sampling.minesweeper import digit_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, name, lambda color, rng: calls.append((color, rng)) or ('#123456',) * 8)
    rng = ControlledRandom(mode=mode)
    assert sample_digit_palette('#eeeeee', rng) == ('#123456',) * 8
    assert calls == [('#eeeeee', rng)]
    assert rng.choices_seen == [(tuple(DIGIT_COLOR_MODE_WEIGHTS), tuple(DIGIT_COLOR_MODE_WEIGHTS.values()))]


@pytest.mark.parametrize('background,group', [('#ffffff', 'dark'), ('#000000', 'light')])
def test_number_limiting_without_perturbation(background, group):
    class NoPerturbationRandom(ControlledRandom):
        def random(self):
            return 0.9

    rng = NoPerturbationRandom()
    source_palette = (LIGHT_CONVENTIONAL_DIGIT_PALETTES if group == 'light'
                      else DARK_CONVENTIONAL_DIGIT_PALETTES)[0]
    assert sample_conventional_digit_palette(background, rng) == tuple(
        limit_foreground_luminance(color, group) for color in source_palette
    )
    rng = NoPerturbationRandom()
    source = (LIGHT_COLORS if group == 'light' else DARK_COLORS)[:8]
    assert sample_multicolor_digit_palette(background, rng) == tuple(
        limit_foreground_luminance(color, group) for color in source
    )
    rng = NoPerturbationRandom(index=3 if group == 'dark' else 2)
    color = sample_monochrome_digit_palette(background, rng)
    source_color = (DARK_COLORS if group == 'dark' else LIGHT_COLORS)[rng.index]
    assert color == (limit_foreground_luminance(source_color, group),) * 8
