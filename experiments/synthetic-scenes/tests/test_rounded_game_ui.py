"""Rounded pill control layout and formatting."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.drawing import font_for
from synthetic_scenes.minesweeper.fonts import resolved_weight
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement
from synthetic_scenes.minesweeper.regions.rounded import _timer_text
from synthetic_scenes.minesweeper.regions.rounded_controls import draw_icon
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("value,expected", [(0, "0:00"), (5, "0:05"), (48, "0:48"),
                                         (65, "1:05"), (128, "2:08"), (999, "16:39"), (3600, "60:00")])
def test_timer_format(value, expected):
    assert _timer_text(value) == expected


@pytest.mark.usefixtures("prepared_fonts")
def test_regular_font():
    assert resolved_weight(font_for("Nunito", 18, False).getTypeface()) == 400


@pytest.mark.parametrize("kind,point,expected", [
    ("flag", (36, 80), (165, 79, 80)), ("flag", (50, 40), (225, 100, 100)),
    ("clock", (60, 22), (96, 125, 152)),
])
def test_icon_colors(kind, point, expected):
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(skia.ColorWHITE)
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), kind)
    assert image_to_pillow(surface.makeImageSnapshot()).getpixel(point) == expected


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1., 1.5, 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_pill_layout(rows, columns, zoom):
    grid = measure_grid(rows, columns, "rounded", 8, zoom)
    layout = region_layout(grid, "rounded", effective_cell_size(8, zoom), zoom,
                           remaining=-12, elapsed=3600)
    counter, timer = layout["mine_counter"], layout["timer"]
    width, height = layout["size"]
    padding = scaled_measurement(12, zoom)
    assert layout["pill_height"] == scaled_measurement(32, zoom)
    assert layout["internal_padding"] == scaled_measurement(10, zoom)
    assert layout["icon_size"] == scaled_measurement(22, zoom)
    assert layout["icon_gap"] == scaled_measurement(6, zoom)
    assert counter[0] == padding and width - timer[2] == padding
    assert timer[0] - counter[2] >= scaled_measurement(12, zoom)
    assert counter[1] == timer[1] == padding
    assert counter[3] == timer[3] == padding + layout["pill_height"]
    gx, gy = layout["grid_origin"]
    assert gx == padding + (width - 2 * padding - grid[0]) // 2
    assert gy == padding + layout["pill_height"] + scaled_measurement(10, zoom)
    assert height == gy + grid[1] + padding
    assert all(type(value) is int for bounds in (layout["size"], layout["grid_origin"], counter, timer) for value in bounds)
    assert layout["size"] == measure_game_region(rows, columns, "rounded", 8, zoom, remaining=-12, elapsed=3600)


@pytest.mark.usefixtures("prepared_fonts")
def test_long_values_and_board_annotation():
    game = generate_game(rows=3, columns=3, mine_count=1, status="active", progress=.4,
                         elapsed_seconds=36000000, seed=42)
    grid, grid_meta = render_board(game, style="rounded", cell_size=24)
    image, meta = render_game_region(game, style="rounded", cell_size=24)
    layout = region_layout(grid.size, "rounded", 24, remaining=1, elapsed=36000000)
    baseline = region_layout(grid.size, "rounded", 24, remaining=1)
    assert layout["timer"][2] - layout["timer"][0] > baseline["timer"][2] - baseline["timer"][0]
    assert image.size == measure_game_region(3, 3, "rounded", 24, remaining=1, elapsed=36000000)
    gx, gy = meta["grid_origin"]
    assert image.crop((gx + 6, gy + 6, gx + 18, gy + 18)).tobytes() == grid.crop((6, 6, 18, 18)).tobytes()
    assert meta["cell_boxes"][0][0] == tuple(v + (gx if i % 2 == 0 else gy)
                                               for i, v in enumerate(grid_meta["cell_boxes"][0][0]))


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fit_with_long_timer_and_gap():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.render import render_scene

    request = {
        "mode": "desktop", "seed": 7, "screen": {"width": 400, "height": 320},
        "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
        "wallpaper": {"category": "procedural", "seed": 2},
        "windows": [{"type": "minesweeper", "content": {
            "rows": 4, "columns": 5, "mine_count": 1, "status": "active",
            "progress": .01, "elapsed_seconds": 3600, "seed": 4,
            "appearance": {"style": "rounded", "cell_size": 64, "zoom": 1.5,
                           "rounded_gap_ratio": .2},
        }}],
    }
    _, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    cell = board["resolved_cell_size"]
    assert cell < 64 and board["style_parameters"]["zoom"] == 1.5
    content = measure_game_region(4, 5, "rounded", cell, 1.5, remaining=1,
                                  elapsed=3600, rounded_gap_ratio=.2)
    window, offset = window_geometry(content, style="modern")
    x, y, right, bottom = resolved["layout"][0]["box"]
    assert (right - x, bottom - y) == window
    assert board["boxes"]["game_region"] == (x + offset[0], y + offset[1],
                                               x + offset[0] + content[0], y + offset[1] + content[1])
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
