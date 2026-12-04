"""Windows 7 display measurement and panel geometry."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout
from synthetic_scenes.minesweeper.regions.windows7 import _display_font, _display_width
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("height", [14, 25, 50])
@pytest.mark.parametrize("value", ["0", "999", "-125", "1250"])
@pytest.mark.usefixtures("prepared_fonts")
def test_display_width_contains_measured_text(height, value):
    font = _display_font(height)
    width = _display_width(height, len(value))
    assert width >= font.measureText(value) + 2 * (.055 + .033 + .15) * height


@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.parametrize("theme", ["blue", "green"])
@pytest.mark.usefixtures("prepared_fonts")
def test_windows7_display_layout_and_grid(theme, zoom):
    game = generate_game(rows=2, columns=3, mine_count=1, status="active",
                         progress=.4, elapsed_seconds=1250, seed=42)
    grid, _ = render_board(game, style="windows7", theme=theme, cell_size=24, zoom=zoom)
    image, meta = render_game_region(game, style="windows7", theme=theme, cell_size=24, zoom=zoom)
    layout = region_layout(grid.size, "windows7", effective_cell_size(24, zoom), zoom)
    assert image.size == measure_game_region(2, 3, "windows7", 24, zoom) == layout["size"]
    assert meta["boxes"]["timer"] == layout["timer"]
    assert meta["boxes"]["mine_counter"] == layout["mine_counter"]
    assert all(type(coordinate) is int for bounds in meta["boxes"].values() for coordinate in bounds)
    assert layout["timer"][2] <= layout["mine_counter"][0]
    assert image.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    gx, gy = layout["grid_origin"]
    assert meta["cell_boxes"][0][0] == (gx, gy, gx + grid.width // 3, gy + grid.height // 2)


@pytest.mark.usefixtures("prepared_fonts")
def test_display_uses_regular_weight():
    from synthetic_scenes.minesweeper.fonts import resolved_weight
    assert resolved_weight(_display_font(100).getTypeface()) == 400


@pytest.mark.parametrize("theme,inner_rim", [
    ("blue", (38, 62, 101)),
    ("green", (41, 75, 48)),
])
def test_display_theme_inner_rim(theme, inner_rim):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.regions.windows7 import _draw_display

    surface = skia.Surface(400, 200)
    _draw_display(surface.getCanvas(), (0, 0, 400, 200), 125, theme)
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((200, 14)) == inner_rim
