"""Typography configuration and shared numeric measurement/rendering."""
from dataclasses import replace
import importlib.util
import math

import pytest

from synthetic_scenes.minesweeper.numeric_typography import (
    DEFAULT_NUMERIC_TYPOGRAPHY,
    NumericTypography, NumericFont, positioned_glyphs,
)


STYLES = ("windows7", "microsoft", "google", "flat", "rounded")
CUSTOM = NumericTypography(
    font_family="Tinos",
    font_weight=700,
    size_scale=1.15,
    horizontal_scale=1.2,
    vertical_scale=1.2,
    character_spacing=0.15,
)


@pytest.mark.parametrize("field,value", [
    ("font_family", "Unknown family"), ("font_family", 1),
    ("font_weight", 500), ("font_weight", 400.0),
    ("size_scale", .74), ("size_scale", 1.16),
    ("horizontal_scale", .79), ("horizontal_scale", 1.21),
    ("vertical_scale", .79), ("vertical_scale", 1.21),
    ("character_spacing", -.01), ("character_spacing", .16),
    ("size_scale", float("nan")), ("vertical_scale", float("inf")),
    ("horizontal_scale", True), ("character_spacing", "0.1"),
])
def test_invalid_typography(field, value):
    with pytest.raises(ValueError):
        replace(DEFAULT_NUMERIC_TYPOGRAPHY, **{field: value})


@pytest.mark.parametrize("field,value", [
    ("font_family", "Press Start 2P"), ("font_weight", 400), ("font_weight", 700),
    ("size_scale", .75), ("size_scale", 1.15),
    ("horizontal_scale", .8), ("horizontal_scale", 1.2),
    ("vertical_scale", .8), ("vertical_scale", 1.2),
    ("character_spacing", 0.0), ("character_spacing", .15),
])
def test_valid_typography(field, value):
    assert getattr(replace(DEFAULT_NUMERIC_TYPOGRAPHY, **{field: value}), field) == value


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("style", STYLES)
def test_explicit_native_typography_preserves_rendering(style):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=5, columns=6, mine_count=4, status="new", seed=42)
    options = dict(style=style, cell_size=24, zoom=1.25, cell_details=False)
    image, metadata = render_game_region(game, **options)
    explicit, explicit_metadata = render_game_region(game, numeric_typography=NumericTypography(), **options)
    assert image.size == explicit.size
    assert image.tobytes() == explicit.tobytes()
    assert metadata == explicit_metadata


@pytest.mark.usefixtures("prepared_fonts")
@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("zoom", [.75, 1.25, 2.0])
@pytest.mark.parametrize("typography", [CUSTOM, NumericTypography(
    font_family="Cousine", size_scale=.75, horizontal_scale=.8,
    vertical_scale=.8, character_spacing=.08,
)])
def test_custom_controls_fit_and_match_measurement(style, zoom, typography):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.geometry import measure_game_region
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=5, columns=6, mine_count=4, status="new", seed=42)
    game["status"] = "active"
    game["elapsed_seconds"] = 1250
    game["flags"].flat[:6] = True
    image, metadata = render_game_region(
        game, style=style, cell_size=24, zoom=zoom, cell_details=False,
        numeric_typography=typography, region_padding_scale=1.5,
    )
    elapsed = min(999, game["elapsed_seconds"]) if style in ("windows7", "google") else game["elapsed_seconds"]
    assert image.size == measure_game_region(
        5, 6, style, 24, zoom, remaining=-2, elapsed=elapsed,
        numeric_typography=typography, region_padding_scale=1.5,
    )
    for name, display in metadata["numeric_displays"].items():
        assert display["box"] == metadata["boxes"][name]
        expected = "-2" if name == "mine_counter" else (
            "20:50" if style in ("microsoft", "rounded") else str(elapsed)
        )
        assert display["text"] == expected
        left, top, right, bottom = display["box"]
        previous = -math.inf
        for index, char in enumerate(display["characters"]):
            assert char["character"] == expected[index]
            x, y, r, b = char["slot_box"]
            assert previous <= x < r and y < b
            previous = r
            ix, iy, ir, ib = char["ink_box"]
            # Skia stores metric bounds in single precision.
            assert left - 1e-3 <= ix < ir <= right + 1e-3
            assert top - 1e-3 <= iy < ib <= bottom + 1e-3


@pytest.mark.usefixtures("prepared_fonts")
def test_spacing_measurement_and_annotations():
    import skia

    from synthetic_scenes.minesweeper.numeric_annotations import draw_numeric_text, measure_numeric_text
    from synthetic_scenes.minesweeper.numeric_typography import make_numeric_font

    font, spacing = make_numeric_font("Arimo", 48, NumericTypography(character_spacing=.12))
    text = "11:01"
    plain, _ = measure_numeric_text(text, font)
    advance, bounds = measure_numeric_text(text, font, spacing)
    assert advance == pytest.approx(plain + (len(text) - 1) * spacing)
    surface = skia.Surface(300, 100)
    x, baseline = 20.0, 70.0
    display = draw_numeric_text(surface.getCanvas(), text, 661, (0, 0, 300, 100),
                                x, baseline, font, "#FFFFFF", spacing=spacing)
    chars = display["characters"]
    for first, second in zip(chars, chars[1:]):
        assert second["slot_box"][0] - first["slot_box"][2] == pytest.approx(spacing)
    ink = [c["ink_box"] for c in chars]
    assert (min(b[0] for b in ink), min(b[1] for b in ink),
            max(b[2] for b in ink), max(b[3] for b in ink)) == pytest.approx(
        (x + bounds.left(), baseline + bounds.top(), x + bounds.right(), baseline + bounds.bottom()),
        abs=1e-4,
    )


@pytest.mark.usefixtures("prepared_fonts")
def test_font_resolution_and_height_fit():

    from synthetic_scenes.minesweeper.fonts import resolved_weight
    from synthetic_scenes.minesweeper.numeric_typography import make_numeric_font

    font, spacing = make_numeric_font("Arimo", 40, CUSTOM, max_ink_height=18)
    from synthetic_scenes.minesweeper.numeric_annotations import measure_numeric_text
    assert resolved_weight(font.font.getTypeface()) == 700
    assert font.font.getScaleX() == pytest.approx(1.)
    assert (font.sx, font.sy) == (CUSTOM.horizontal_scale, CUSTOM.vertical_scale)
    assert spacing == pytest.approx(font.font.getSize() * font.sx * CUSTOM.character_spacing)
    _, bounds = measure_numeric_text("0123456789-:", font, spacing)
    assert bounds.height() <= 18 + 1e-5


def test_classic_rejects_font_override():
    from synthetic_scenes.minesweeper.geometry import region_layout

    with pytest.raises(ValueError, match="seven-segment"):
        region_layout((120, 120), "classic", 24, numeric_typography=CUSTOM)


@pytest.mark.parametrize('extra', [0., .01, 2.])
def test_minimum_gap_only_adds_needed_space(extra):
    class Font:
        def getSize(self): return 10.
        def measureText(self, ch): return {'1': 2., '8': 6., ':': 2.}[ch]

    from unittest.mock import patch
    metrics = {'1': (0., -.5, .2, 0.), '8': (.1, -.5, .5, 0.), ':': (0., -.4, .1, 0.)}
    font = NumericFont(Font(), 'fake', False, 1., 1., 1.)
    with patch('synthetic_scenes.minesweeper.legibility.normalized_glyph_bounds',
               side_effect=lambda family, bold, ch: (metrics[ch],)):
        text = '1118:8'
        glyphs = list(positioned_glyphs(text, font, extra))
        for i, (a, b) in enumerate(zip(glyphs, glyphs[1:])):
            natural = a[1] + extra + 10 * metrics[text[i+1]][0] - 10 * metrics[text[i]][2]
            assert b[2][0] - a[2][2] == pytest.approx(max(1., natural))
            assert b[0] >= a[0] + a[1] + extra - 1e-9


@pytest.mark.skipif(importlib.util.find_spec('skia') is None, reason='Skia required')
@pytest.mark.usefixtures('prepared_fonts')
@pytest.mark.parametrize('text', ['111', '888', '-825', '16:39'])
def test_outline_run_gap_matches_annotations(text):
    import skia
    from synthetic_scenes.minesweeper.numeric_annotations import draw_numeric_text, measure_numeric_text
    from synthetic_scenes.minesweeper.numeric_typography import make_numeric_font
    typography = NumericTypography(font_family='Jersey 10' if text == '111' else 'Patrick Hand',
                                   horizontal_scale=1.1, vertical_scale=.9)
    font, spacing = make_numeric_font('Arimo', 12., typography, min_ink_gap=2.)
    advance, bounds = measure_numeric_text(text, font, spacing)
    surface = skia.Surface(160, 64)
    display = draw_numeric_text(surface.getCanvas(), text, 0, (0, 0, 160, 64),
                                12., 32., font, '#000000', spacing=spacing)
    ink = [ch['ink_box'] for ch in display['characters']]
    for a, b in zip(ink, ink[1:]):
        assert b[0] - a[2] >= 2. - 1e-7
    assert min(b[0] for b in ink) == pytest.approx(12 + bounds.left(), abs=1e-5)
    assert max(b[2] for b in ink) == pytest.approx(12 + bounds.right(), abs=1e-5)
    assert display['characters'][-1]['slot_box'][2] == pytest.approx(12 + advance)
