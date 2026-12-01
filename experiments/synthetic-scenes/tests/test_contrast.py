"""Foreground contrast math and analytical revealed-surface bounds."""

import math

import pytest

from synthetic_scenes.minesweeper.color_sampling import relative_luminance
from synthetic_scenes.minesweeper.contrast import (
    DIGIT_MIN_CONTRAST, contrast_ratio, feasible_luminance_ranges,
    minimum_contrast, revealed_surface_spans,
)
from synthetic_scenes.minesweeper.palette import BoardPalette


def test_relative_luminance_and_contrast():
    assert DIGIT_MIN_CONTRAST == 3.0
    assert contrast_ratio('#000000', '#ffffff') == pytest.approx(21)
    assert contrast_ratio('#aabbcc', '#aabbcc') == pytest.approx(1)
    assert contrast_ratio('#ff0000', '#ffffff') == pytest.approx(4.0, abs=0.002)
    assert contrast_ratio('#000000', '#808080') == pytest.approx(5.317, abs=0.002)
    for a, b in (('#ff0000', '#00ff00'), ('#000000', '#ffffff'), ('#123456', '#abcdef')):
        assert contrast_ratio(a, b) == contrast_ratio(b, a)
        assert 1 <= contrast_ratio(a, b) <= 21


def test_minimum_contrast_against_continuous_and_separate_backgrounds():
    gray = '#808080'
    y = relative_luminance(gray)
    assert minimum_contrast(gray, ((0.6, 0.6),)) == pytest.approx(0.65 / (y + 0.05))
    assert minimum_contrast(gray, ((0.4, 0.8),)) == pytest.approx(0.45 / (y + 0.05))
    assert minimum_contrast(gray, ((0.0, 0.1),)) == pytest.approx((y + 0.05) / 0.15)
    assert minimum_contrast(gray, ((0.1, 0.4),)) == 1
    assert minimum_contrast(gray, ((y, 0.9),)) == 1
    assert minimum_contrast(gray, ((0.0, y),)) == 1
    assert minimum_contrast(gray, ((0.0, 0.0), (0.4, 0.4))) == pytest.approx(0.45 / (y + 0.05))
    assert minimum_contrast(gray, ((0.0, 0.0), (1.0, 1.0))) > 1


def assert_ranges(actual, expected):
    assert len(actual) == len(expected)
    for a, b in zip(actual, expected):
        assert a == pytest.approx(b, abs=1e-12)


def test_feasible_ranges_solid_and_gradient():
    assert_ranges(feasible_luminance_ranges(((0.8, 0.8),), 3), ((0, 0.85 / 3 - 0.05),))
    assert_ranges(feasible_luminance_ranges(((0.05, 0.05),), 3), ((0.25, 1),))
    assert_ranges(feasible_luminance_ranges(((0.2, 0.2),), 3), ((0, 1 / 30), (0.7, 1)))
    assert_ranges(feasible_luminance_ranges(((0.2, 0.4),), 3), ((0, 1 / 30),))
    assert feasible_luminance_ranges(((0, 1),), 3) == ()
    assert feasible_luminance_ranges(((0, 1),), 1) == ((0.0, 1.0),)
    assert_ranges(feasible_luminance_ranges(((0, 0),), 21), ((1, 1),))
    assert_ranges(feasible_luminance_ranges(((1, 1),), 21), ((0, 0),))
    assert feasible_luminance_ranges(((0, 0), (1, 1)), 21) == ()


def test_feasible_intersection_preserves_checkerboard_gap():
    spans = ((0.01, 0.01), (0.9, 0.9))
    result = feasible_luminance_ranges(spans, 3)
    assert_ranges(result, ((0.13, 0.95 / 3 - 0.05),))
    assert feasible_luminance_ranges(((0.01, 0.9),), 3) == ()
    assert result == feasible_luminance_ranges(tuple(reversed(spans)), 3)
    assert feasible_luminance_ranges(((0.05, 0.05), (0.8, 0.8)), 4) == ()


@pytest.mark.parametrize('spans', [(), None, ((0.2,),), ((0.4, 0.3),), ((-0.1, 0.2),),
                                    ((0, 1.1),), ((math.nan, 0.5),), ((0, math.inf),),
                                    ((True, 0.5),), ('bad',)])
def test_invalid_background_intervals(spans):
    with pytest.raises(ValueError):
        minimum_contrast('#000000', spans)
    with pytest.raises(ValueError):
        feasible_luminance_ranges(spans, 3)


@pytest.mark.parametrize('ratio', [0, 0.99, 21.1, math.nan, math.inf, -math.inf, True, '3'])
def test_invalid_thresholds(ratio):
    with pytest.raises(ValueError):
        feasible_luminance_ranges(((0.5, 0.5),), ratio)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_builtin_resolved_surface_spans(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.renderer import STYLES

    spans = revealed_surface_spans(style)
    assert spans == revealed_surface_spans(style)
    assert all(0 <= lower <= upper <= 1 for lower, upper in spans)
    theme = STYLES[style].THEMES['default']
    if style == 'classic':
        assert spans == ((relative_luminance(theme[0]),) * 2,)
    elif style in ('flat', 'rounded'):
        assert spans == ((relative_luminance(theme[1]),) * 2,)
    elif style == 'google':
        assert spans == tuple((value, value) for value in sorted(map(relative_luminance, theme[1])))
    elif style == 'microsoft':
        assert spans == ((relative_luminance('#aeb4b9'), 1.0),)
    else:
        from synthetic_scenes.minesweeper.styles.windows7 import revealed_gradient_colors
        bright, _ = revealed_gradient_colors(theme['opened_light'])
        assert spans == ((relative_luminance(theme['opened_dark']), relative_luminance(bright)),)


@pytest.mark.parametrize('style', ['classic', 'flat', 'rounded'])
def test_solid_faces_exclude_decorative_colors(style):
    pytest.importorskip('skia')
    kwargs = {'covered': '#333333', 'revealed': '#abcdef'}
    kwargs.update({'revealed_edge': '#000000'} if style in ('classic', 'flat') else {'gap_background': '#000000'})
    assert revealed_surface_spans(style, BoardPalette(**kwargs)) == ((relative_luminance('#abcdef'),) * 2,)


def test_google_uses_separate_resolved_parity_colors():
    pytest.importorskip('skia')
    palette = BoardPalette(covered='#777777', revealed='#aabbcc', revealed_alt='#ddeeff', boundary='#000000')
    expected = tuple((v, v) for v in sorted(map(relative_luminance, ('#aabbcc', '#ddeeff'))))
    assert revealed_surface_spans('google', palette) == expected
    assert len(revealed_surface_spans('google', {'covered': '#777777', 'revealed': '#aabbcc'})) == 2


def test_gradient_bounds_enclose_mixed_hue_endpoints():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.color_sampling import mix_rgb
    from synthetic_scenes.minesweeper.styles.windows7 import highlight_multiplier, revealed_gradient_colors

    microsoft = BoardPalette(covered='#333333', revealed='#ff0000', revealed_rim='#00ff00', revealed_edge='#ffffff')
    low, high = revealed_surface_spans('microsoft', microsoft)[0]
    for index in range(101):
        luminance = relative_luminance(mix_rgb('#ff0000', '#00ff00', index / 100))
        assert low <= luminance <= high
    windows = BoardPalette(covered='#777777', revealed='#242424', revealed_dark='#ff0000',
                           revealed_light='#00ff00', revealed_edge='#ffffff')
    low, high = revealed_surface_spans('windows7', windows)[0]
    for index in range(101):
        tone = mix_rgb('#ff0000', '#00ff00', index / 100)
        bright, base = revealed_gradient_colors(tone, highlight_multiplier(windows.revealed))
        for color in (bright, base):
            assert low <= relative_luminance(color) <= high


def test_windows7_adaptive_highlight_and_override_fallback():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.styles.windows7 import highlight_multiplier, revealed_gradient_colors

    palette = BoardPalette(covered='#808080', revealed='#242424', revealed_dark='#303030', revealed_light='#505050')
    low, high = revealed_surface_spans('windows7', palette)[0]
    bright, _ = revealed_gradient_colors('#505050', highlight_multiplier(palette.revealed))
    assert low == pytest.approx(relative_luminance('#303030'))
    assert high == pytest.approx(relative_luminance(bright))
    assert high < relative_luminance(revealed_gradient_colors('#505050', 1.0)[0])
    assert revealed_surface_spans('windows7', {'covered': '#808080', 'revealed': '#242424'})


def test_invalid_style_theme_and_override():
    pytest.importorskip('skia')
    with pytest.raises(ValueError):
        revealed_surface_spans('unknown')
    with pytest.raises(ValueError):
        revealed_surface_spans('classic', theme='unknown')
    with pytest.raises(ValueError):
        revealed_surface_spans('classic', {'covered': '#000000', 'revealed': '#ffffff', 'revealed_rim': '#999999'})


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_sampled_auxiliary_palette_uses_production_resolver(style):
    pytest.importorskip('skia')
    from random import Random
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.renderer import STYLES

    primary = BoardPalette(covered='#777777', revealed='#dddddd')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    surfaces = STYLES[style].resolve_palette(palette)
    spans = revealed_surface_spans(style, palette)
    if style == 'classic':
        colors = (surfaces['revealed_face'],)
    elif style in ('flat', 'rounded'):
        colors = (surfaces['revealed'],)
    elif style == 'google':
        colors = surfaces['revealed']
    elif style == 'microsoft':
        colors = (surfaces['revealed_center'], surfaces['revealed_rim'])
    else:
        colors = (surfaces['opened_dark'], surfaces['opened_light'])
    for color in colors:
        value = relative_luminance(color)
        assert any(lower <= value <= upper for lower, upper in spans)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_covered_and_flagged_surface_analysis(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.contrast import covered_surface_spans, flagged_surface_spans
    from synthetic_scenes.minesweeper.renderer import STYLES

    covered = covered_surface_spans(style)
    flagged = flagged_surface_spans(style)
    assert covered == covered_surface_spans(style)
    assert all(0 <= lower <= upper <= 1 for lower, upper in (*covered, *flagged))
    if style != 'microsoft':
        assert flagged == covered
    if style == 'google':
        expected = sorted(relative_luminance(color) for color in STYLES[style].THEMES['default'][0])
        assert covered == tuple((value, value) for value in expected)


def test_microsoft_flagged_and_covered_rims_are_independent():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.contrast import covered_surface_spans, flagged_surface_spans

    base = dict(covered='#808080', revealed='#dddddd', covered_rim='#606060',
                flag_surface='#e0b080', flag_rim='#a07050', gap_background='#000000')
    palette = BoardPalette(**base)
    assert covered_surface_spans('microsoft', palette) == ((relative_luminance('#606060'),
                                                             relative_luminance('#808080')),)
    assert flagged_surface_spans('microsoft', palette) == ((relative_luminance('#a07050'),
                                                             relative_luminance('#e0b080')),)
    same = BoardPalette(**{**base, 'flag_surface': base['covered'], 'flag_rim': base['covered_rim']})
    assert covered_surface_spans('microsoft', same) == flagged_surface_spans('microsoft', same)


def test_windows7_covered_glass_bounds_include_gradient_and_reflection():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.color_sampling import mix_rgb
    from synthetic_scenes.minesweeper.contrast import covered_surface_spans
    from synthetic_scenes.minesweeper.styles import windows7

    palette = BoardPalette(covered='#303030', revealed='#dddddd', covered_dark='#ff0000',
                           covered_light='#00ff00', covered_edge='#ffffff')
    low, high = covered_surface_spans('windows7', palette)[0]
    highlight = windows7.highlight_multiplier(palette.covered)
    alpha = windows7.covered_reflection_alpha(highlight) / 255
    for index in range(101):
        tone = mix_rgb(palette.covered_dark, palette.covered_light, index / 100)
        stops = (*windows7.covered_glass_colors(tone, '#000000', highlight),
                 windows7.covered_specular_color(tone, highlight))
        for stop in stops:
            for color in (stop, mix_rgb(stop, '#ffffff', alpha)):
                assert low <= relative_luminance(color) <= high
    other_edge = palette.model_copy(update={'covered_edge': '#000000'})
    assert covered_surface_spans('windows7', other_edge) == ((low, high),)
