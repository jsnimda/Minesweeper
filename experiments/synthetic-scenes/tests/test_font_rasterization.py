"""Shared font policy and scaled glyph raster regression tests."""
import pytest

skia = pytest.importorskip('skia')

from PIL import ImageChops, Image
from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.drawing import font_for, font_text
from synthetic_scenes.minesweeper.legibility import normalized_glyph_bounds
from synthetic_scenes.minesweeper.numeric_annotations import draw_numeric_text
from synthetic_scenes.minesweeper.numeric_typography import NumericTypography, make_numeric_font


# Effective typography of two previously corrupted numeric displays. Both
# also reproduce malformed individual cell digits on the FreeType backend.
TRANSFORMS = (
    (26.280834455401703, 1.0909263345323335, 0.8759603257214004),
    (15.380910705862858, 0.913554549474003, 1.0797393969377658),
)
DIGITS = '0123456789'


@pytest.mark.usefixtures('prepared_fonts')
def test_board_and_numeric_fonts_use_shared_outline_policy():
    cell = font_for('Patrick Hand', 24, False)
    native, _ = make_numeric_font('Arimo', 24)
    custom, _ = make_numeric_font('Arimo', 24, NumericTypography(
        font_family='Patrick Hand', horizontal_scale=1.1, vertical_scale=.9,
    ))
    for font in (cell, native, custom.font):
        assert font.getHinting() == skia.FontHinting.kNone
        assert not font.isEmbeddedBitmaps()
        assert font.getEdging() == skia.Font.Edging.kAntiAlias
    assert cell is not font_for('Patrick Hand', 24, False)


@pytest.mark.usefixtures('prepared_fonts')
@pytest.mark.parametrize('em,sx,sy', TRANSFORMS, ids=('counter', 'timer'))
@pytest.mark.parametrize('renderer', ('cell', 'numeric'))
def test_scaled_patrick_hand_preserves_digit_geometry(em, sx, sy, renderer):
    """Check visible glyphs rather than relying on platform-specific metric boxes."""
    family = 'Patrick Hand'
    outlines = normalized_glyph_bounds(family, False, DIGITS)
    cell_size = 64
    if renderer == 'cell':
        font = font_for(family, em, False)
    else:
        font, spacing = make_numeric_font(family, em, NumericTypography(
            horizontal_scale=sx, vertical_scale=sy, character_spacing=.1,
        ))

    for digit, (_, top, _, bottom) in zip(DIGITS, outlines, strict=True):
        surface = skia.Surface(cell_size, cell_size)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorWHITE)
        if renderer == 'cell':
            font_text(canvas, digit, 32, 32, font, '#000000', cell_size,
                      font_sx=sx, font_sy=sy)
        else:
            draw_numeric_text(canvas, digit, int(digit), (0, 0, 64, 64),
                              16, 40, font, '#000000', spacing=spacing)
        image = image_to_pillow(surface.makeImageSnapshot()).convert('L')
        ink = ImageChops.difference(image, Image.new('L', image.size, 255)).getbbox()
        assert ink is not None, (renderer, digit, em, sx, sy)
        assert 0 < ink[0] < ink[2] < cell_size
        assert 0 < ink[1] < ink[3] < cell_size
        expected_height = (bottom - top) * em * sy
        # Permit raster rounding and antialiasing fringes without accepting
        # the severe vertical collapse or stretching observed with hinting.
        assert ink[3] - ink[1] == pytest.approx(expected_height, abs=3), (
            renderer, digit, em, sx, sy, ink, expected_height,
        )
