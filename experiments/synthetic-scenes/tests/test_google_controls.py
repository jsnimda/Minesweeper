"""Google toolbar icon and typography contracts."""
import numpy as np
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.drawing import font_for
from synthetic_scenes.minesweeper.fonts import resolved_weight
from synthetic_scenes.minesweeper.regions.google_controls import draw_icon
from synthetic_scenes.minesweeper.regions.google import _timer_text
from synthetic_scenes.minesweeper.renderer import render_game_region


@pytest.mark.parametrize("value,expected", [(0, "0"), (5, "5"), (48, "48"), (999, "999"), (1000, "999"), (3600, "999")])
def test_timer_format(value, expected):
    assert _timer_text(value) == expected


@pytest.mark.usefixtures("prepared_fonts")
def test_regular_font_weight():
    assert resolved_weight(font_for("Arimo", 18, False).getTypeface()) == 400


@pytest.mark.parametrize("kind", ["flag", "stopwatch"])
@pytest.mark.parametrize("size", [14, 21, 28, 42, 56, 120])
def test_icon_containment(kind, size):
    surface = skia.Surface(size + 20, size + 20)
    surface.getCanvas().clear(skia.ColorWHITE)
    draw_icon(surface.getCanvas(), (10, 10, size + 10, size + 10), kind)
    image = np.asarray(image_to_pillow(surface.makeImageSnapshot()))
    changed = np.any(image != 255, axis=2)
    assert changed[10:size + 10, 10:size + 10].any()
    changed[10:size + 10, 10:size + 10] = False
    assert not changed.any()


def test_icon_colors():
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(skia.ColorWHITE)
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "flag")
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((36, 80)) == (165, 66, 32)
    assert image.getpixel((50, 40)) == (244, 81, 30)
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "stopwatch")
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((60, 15)) == (251, 192, 45)
    assert image.getpixel((45, 65)) == (255, 253, 244)


@pytest.mark.usefixtures("prepared_fonts")
def test_board_flag_design_does_not_change_toolbar():
    game = generate_game(rows=9, columns=9, mine_count=10, status="active", progress=.7, seed=42)
    first, meta = render_game_region(game, style="google", cell_size=24, flag_design="classic")
    second, other = render_game_region(game, style="google", cell_size=24, flag_design="waving")
    assert meta["boxes"] == other["boxes"]
    assert first.crop(meta["boxes"]["mine_counter"]).tobytes() == second.crop(other["boxes"]["mine_counter"]).tobytes()
