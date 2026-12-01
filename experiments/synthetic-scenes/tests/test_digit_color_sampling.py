"""Conventional digit palette adaptation and quantized contrast."""

from colorsys import rgb_to_hls
from random import Random

import pytest

from synthetic_scenes.minesweeper.color_sampling import relative_luminance
from synthetic_scenes.minesweeper.contrast import feasible_luminance_ranges, minimum_contrast, revealed_surface_spans
from synthetic_scenes.minesweeper.digit_color_sampling import (
    CONVENTIONAL_DIGIT_PALETTES, DigitColorAdaptationError, adapt_digit_color,
    adapt_digit_palette, sample_conventional_digit_palette,
)
from synthetic_scenes.minesweeper.digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS
from synthetic_scenes.minesweeper.palette import BoardPalette


def hls(color):
    return rgb_to_hls(*(channel / 255 for channel in bytes.fromhex(color[1:])))


def test_conventional_sources_are_distinct_original_palettes():
    assert CONVENTIONAL_DIGIT_PALETTES == (DIGIT_COLORS, MICROSOFT_COLORS, GOOGLE_COLORS)
    assert len(set(CONVENTIONAL_DIGIT_PALETTES)) == 3
    assert all(len(palette) == 8 for palette in CONVENTIONAL_DIGIT_PALETTES)
    assert DIGIT_COLORS[0] == '#0000ff' and DIGIT_COLORS[7] == '#808080'
    assert GOOGLE_COLORS[0] == '#1976d2' and MICROSOFT_COLORS[0] == '#009db8'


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


def test_palette_adaptation_and_deterministic_uniform_selection():
    spans = ((0.8, 0.8),)
    original = ('#000000', '#ffffff', '#ff0000', '#777777', '#0000ff', '#00ff00', '#111111', '#808080')
    adapted = adapt_digit_palette(original, spans)
    assert len(adapted) == 8 and adapted[0] == original[0] and adapted[6] == original[6]
    assert all(minimum_contrast(color, spans) >= 3 for color in adapted)
    assert adapted == adapt_digit_palette(original, spans)
    first, second = Random(30), Random(30)
    assert [sample_conventional_digit_palette(spans, first) for _ in range(5)] == [
        sample_conventional_digit_palette(spans, second) for _ in range(5)
    ]
    with pytest.raises(DigitColorAdaptationError):
        adapt_digit_palette(original, ((0.0, 1.0),))
    with pytest.raises(ValueError):
        adapt_digit_palette(original[:7], spans)
    with pytest.raises(ValueError):
        adapt_digit_color('#invalid', spans)
    with pytest.raises(ValueError):
        adapt_digit_color('#000000', spans, float('nan'))


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('appearance', ['default', 'light', 'dark'])
def test_style_surface_and_renderer_compatibility(style, appearance):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.renderer import render_board

    if appearance == 'default':
        palette = None
    else:
        primary = BoardPalette(covered='#777777', revealed='#dedede') if appearance == 'light' else (
            BoardPalette(covered='#626262', revealed='#2c2c2c')
        )
        palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = revealed_surface_spans(style, palette)
    colors = adapt_digit_palette(DIGIT_COLORS, spans)
    assert all(minimum_contrast(color, spans) >= 3 for color in colors)
    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    _, metadata = render_board(game, style=style, palette_override=palette, digit_palette=colors)
    assert metadata['style_parameters']['digit_palette'] == list(colors)


def test_source_selection_uses_only_one_caller_rng_choice():
    class ChoosingRandom:
        def __init__(self, selection):
            self.selection = selection
            self.calls = []

        def choice(self, options):
            self.calls.append(options)
            return options[self.selection]

    spans = ((0.85, 0.85),)
    for index, source in enumerate(CONVENTIONAL_DIGIT_PALETTES):
        rng = ChoosingRandom(index)
        result = sample_conventional_digit_palette(spans, rng)
        assert rng.calls == [CONVENTIONAL_DIGIT_PALETTES]
        assert result == adapt_digit_palette(source, spans)
