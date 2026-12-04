"""Microsoft ambient background and sidebar shadow."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region
from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient, _draw_sidebar
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("width,height", [(200, 100), (100, 200), (160, 160)])
def test_ambient_gradient_center_and_clamp(width, height):
    surface = skia.Surface(width, height)
    _draw_ambient(surface.getCanvas(), width, height)
    image = image_to_pillow(surface.makeImageSnapshot())
    center = image.getpixel((int(.30 * width), int(.20 * height)))
    assert center == pytest.approx((66, 75, 92), abs=2)
    far = image.getpixel((width - 1, height - 1))
    assert all(a <= b for a, b in zip(far, center))
    assert far[0] >= 38 and far[1] >= 42 and far[2] >= 53


@pytest.mark.parametrize("zoom", [.5, 1.0, 2.0])
def test_sidebar_shadow_is_contained_and_scales(zoom):
    surface = skia.Surface(100, 40)
    surface.getCanvas().clear(skia.ColorWHITE)
    _draw_sidebar(surface.getCanvas(), 20, 70, 40, zoom)
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((19, 20)) == (255, 255, 255)
    left = image.getpixel((20, 20))
    end = image.getpixel((20 + int(8 * zoom), 20))
    assert all(a < b for a, b in zip(left, end))
    assert end == (32, 33, 43)
    assert image.getpixel((95, 20)) == (255, 255, 255)


@pytest.mark.parametrize("zoom", [.75, 1.0, 1.5])
@pytest.mark.usefixtures("prepared_fonts")
def test_board_palette_keeps_background_and_annotations(zoom):
    game = generate_game(rows=4, columns=5, mine_count=3, status="new", seed=42)
    image, meta = render_game_region(game, style="microsoft", cell_size=24, zoom=zoom)
    custom, changed = render_game_region(game, style="microsoft", cell_size=24, zoom=zoom,
                                         palette_override={"covered": "#507CAC", "revealed": "#CFD7DE"})
    assert image.size == custom.size == measure_game_region(4, 5, "microsoft", 24, zoom)
    assert meta["boxes"] == changed["boxes"]
    assert meta["cell_boxes"] == changed["cell_boxes"]
    assert image.getpixel((0, 0)) == custom.getpixel((0, 0))
    for control in ("mine_counter", "timer"):
        assert image.crop(meta["boxes"][control]).tobytes() == custom.crop(changed["boxes"][control]).tobytes()
    grid, _ = render_board(game, style="microsoft", cell_size=24, zoom=zoom)
    gx, gy = meta["grid_origin"]
    center = meta["style_parameters"]["cell_size"] // 2
    assert image.getpixel((gx + center, gy + center)) == grid.getpixel((center, center))
