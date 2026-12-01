"""Tests for inventory-based digit sampling and retained shared adaptation."""

from colorsys import rgb_to_hls
from random import Random
import re

import pytest

from synthetic_scenes.minesweeper.color_sampling import relative_luminance, foreground_colors, limit_foreground_luminance
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS
from synthetic_scenes.minesweeper.contrast import feasible_luminance_ranges, minimum_contrast
from synthetic_scenes.minesweeper.digit_color_sampling import (
    DIGIT_COLOR_MODE_WEIGHTS, DARK_CONVENTIONAL_DIGIT_PALETTES, LIGHT_CONVENTIONAL_DIGIT_PALETTES,
    DigitColorAdaptationError, adapt_digit_color, sample_digit_palette,
    sample_conventional_digit_palette, sample_monochrome_digit_palette, sample_multicolor_digit_palette,
)
from synthetic_scenes.minesweeper.digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS


def hls(color):
    return rgb_to_hls(*(channel / 255 for channel in bytes.fromhex(color[1:])))


def test_valid_colors_remain_exact_and_achromatic_adaptation():
    assert adapt_digit_color('#0000FF', ((1.0, 1.0),)) == '#0000FF'
    assert adapt_digit_color('#ffffff', ((1.0, 1.0),)) == '#949494'
    assert adapt_digit_color('#000000', ((0.0, 0.0),)) == '#5a5a5a'
    assert adapt_digit_color('#808080', ((0.0, 0.0),)) == '#808080'


def test_adaptation_selects_closer_lightness_not_fixed_direction():
    background = ((0.2, 0.2),)
    lighter = adapt_digit_color('#888888', background)
    darker = adapt_digit_color('#666666', background)
    assert hls(lighter)[1] > hls('#888888')[1]
    assert hls(darker)[1] < hls('#666666')[1]
    assert minimum_contrast(lighter, background) >= 3
    assert minimum_contrast(darker, background) >= 3


def test_chromatic_adaptation_preserves_hue_and_saturation_to_quantization():
    original = '#aa4466'
    result = adapt_digit_color(original, ((0.05, 0.05),))
    assert minimum_contrast(result, ((0.05, 0.05),)) >= 3
    h1, _, s1 = hls(original)
    h2, _, s2 = hls(result)
    assert h2 == pytest.approx(h1, abs=0.01)
    assert s2 == pytest.approx(s1, abs=0.02)
    assert adapt_digit_color(original, ((0.05, 0.05),)) == result


def test_intermediate_feasible_ranges_and_quantization():
    spans = ((0.01, 0.01), (0.9, 0.9))
    assert feasible_luminance_ranges(spans, 3)
    result = adapt_digit_color('#000000', spans)
    assert 0.13 <= relative_luminance(result) <= 0.95 / 3 - 0.05
    assert minimum_contrast(result, spans) >= 3
    # White's nearest continuous boundary is #959595, which quantizes above
    # the allowed luminance. The next gray is the valid #949494.
    assert minimum_contrast('#959595', ((1.0, 1.0),)) < 3
    assert adapt_digit_color('#ffffff', ((1.0, 1.0),)) == '#949494'


def test_singleton_and_incompatible_backgrounds():
    assert adapt_digit_color('#ff0000', ((0.0, 0.0),), 21) == '#ffffff'
    assert adapt_digit_color('#ff0000', ((1.0, 1.0),), 21) == '#000000'
    with pytest.raises(DigitColorAdaptationError, match='No feasible'):
        adapt_digit_color('#ff0000', ((0.0, 1.0),))
    # This narrow feasible interval falls between adjacent 8-bit grays.
    spans = ((0.0, 0.0), (0.4001, 0.4001))
    assert feasible_luminance_ranges(spans, 3)
    with pytest.raises(DigitColorAdaptationError, match='No quantized'):
        adapt_digit_color('#808080', spans)




def test_foreground_selection_uses_relative_luminance(monkeypatch):
    from synthetic_scenes.minesweeper import color_sampling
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
    assert DIGIT_COLORS == ('#0000ff', '#008000', '#ff0000', '#000080', '#800000', '#008080', '#000000', '#808080')
    assert MICROSOFT_COLORS == ('#009db8', '#698323', '#b82759', '#2858a9', '#9e352b', '#007e80', '#303030', '#777777')
    assert GOOGLE_COLORS == ('#1976d2', '#388e3c', '#d32f2f', '#7b1fa2', '#ff8f00', '#00838f', '#424242', '#616161')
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
    from synthetic_scenes.minesweeper import digit_color_sampling as sampling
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
    from synthetic_scenes.minesweeper import digit_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append(color) or '#123456')
    rng = ControlledRandom(2)
    assert sample_monochrome_digit_palette('#ffffff', rng) == (limit_foreground_luminance('#123456', 'dark'),) * 8
    assert rng.choice_population is DARK_COLORS and calls == [DARK_COLORS[2]]


def test_multicolor_distinct_sources_independent_perturbation_no_retry(monkeypatch):
    from synthetic_scenes.minesweeper import digit_color_sampling as sampling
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
    from synthetic_scenes.minesweeper import digit_color_sampling as sampling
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
