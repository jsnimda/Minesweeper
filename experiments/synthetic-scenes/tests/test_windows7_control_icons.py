"""Windows 7 control icon containment, variants and layout."""
import numpy as np
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region
from synthetic_scenes.minesweeper.regions.windows7_icons import draw_control_icon
from synthetic_scenes.minesweeper.renderer import render_game_region


def icon_image(kind):
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(skia.ColorWHITE)
    draw_control_icon(surface.getCanvas(), (14, 14, 106, 106), kind)
    return image_to_pillow(surface.makeImageSnapshot())


def test_badges_are_contained_and_symbols_distinct():
    images = {kind: np.asarray(icon_image(kind)) for kind in ("badge", "clock", "mine", "flower")}
    for image in images.values():
        changed = np.any(image != 255, axis=2)
        assert changed[14:106, 14:106].any()
        changed[14:106, 14:106] = False
        assert not changed.any()
    for kind in ("clock", "mine", "flower"):
        assert np.any(images[kind] != images["badge"])
    assert np.any(images["mine"] != images["flower"])


@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("theme", ["blue", "green"])
@pytest.mark.usefixtures("prepared_fonts")
def test_variant_and_board_symbol_independence(theme, zoom):
    game = generate_game(rows=3, columns=3, mine_count=2, status="lost", progress=.4, seed=42)
    mine, meta = render_game_region(game, style="windows7", theme=theme, cell_size=24, zoom=zoom)
    flower, flower_meta = render_game_region(game, style="windows7", theme=theme, cell_size=24,
                                             zoom=zoom, mine_variant="flower")
    custom, custom_meta = render_game_region(game, style="windows7", theme=theme, cell_size=24,
                                             zoom=zoom, mine_design="cartoon_bomb")
    assert mine.size == flower.size == custom.size == measure_game_region(3, 3, "windows7", 24, zoom)
    assert meta["boxes"] == flower_meta["boxes"] == custom_meta["boxes"]
    x, y, right, bottom = meta["boxes"]["mine_counter"]
    size = bottom - y
    icon = (right - size, y, right, bottom)
    assert mine.crop(icon).tobytes() != flower.crop(icon).tobytes()
    assert mine.crop(icon).tobytes() == custom.crop(icon).tobytes()
    timer = meta["boxes"]["timer"]
    assert mine.crop(timer).tobytes() == flower.crop(timer).tobytes()
    # The numeric portion of the mine counter is unaffected by icon changes.
    display = (x, y, right - size, bottom)
    assert mine.crop(display).tobytes() == flower.crop(display).tobytes()
