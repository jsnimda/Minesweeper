"""Flat header formatting, layout and geometric icons."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.drawing import color, font_for
from synthetic_scenes.minesweeper.fonts import resolved_weight
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement
from synthetic_scenes.minesweeper.regions.flat import _timer_text
from synthetic_scenes.minesweeper.regions.flat_controls import draw_icon
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("value,expected", [(0, "000"), (5, "005"), (48, "048"),
                                         (128, "128"), (999, "999"), (1000, "1000"), (3600, "3600")])
def test_timer_format(value, expected):
    assert _timer_text(value) == expected


@pytest.mark.usefixtures("prepared_fonts")
def test_cousine_regular():
    assert resolved_weight(font_for("Cousine", 16, False).getTypeface()) == 400


@pytest.mark.parametrize("background", ["#292929", "#447755"])
def test_mine_cutout_is_transparent(background):
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(color(background))
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "mine")
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((48, 48)) == tuple(bytes.fromhex(background[1:]))
    assert image.getpixel((60, 60)) == (238, 238, 238)
    assert image.getpixel((60, 20)) == (238, 238, 238)


def test_custom_mine_foreground_keeps_cutout_transparent():
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(color("#ffffff"))
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "mine", foreground="#000000")
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((48, 48)) == (255, 255, 255)
    assert image.getpixel((60, 60)) == (0, 0, 0)
    assert image.getpixel((60, 20)) == (0, 0, 0)


@pytest.mark.parametrize("foreground,expected", [("#EEEEEE", (238, 238, 238)),
                                                   ("#000000", (0, 0, 0))])
def test_clock_foreground(foreground, expected):
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(color("#ffffff"))
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "clock", foreground=foreground)
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((60, 22)) == expected


@pytest.mark.parametrize("background,expected", [(None, "#EEEEEE"), ("#ffffff", "#000000"),
                                                 ("#101010", "#EEEEEE")])
@pytest.mark.usefixtures("prepared_fonts")
def test_header_uses_same_foreground_for_text_and_icons(monkeypatch, background, expected):
    from synthetic_scenes.minesweeper.regions import flat

    text_colors = []
    icons = []

    class Canvas:
        def clear(self, *args):
            pass

        def drawString(self, value, x, y, font, paint):
            text_colors.append(paint.getColor())

    def capture_icon(canvas, bounds, kind, *, foreground):
        icons.append((kind, foreground))

    monkeypatch.setattr(flat, "draw_icon", capture_icon)
    layout = region_layout((24, 24), "flat", 8)
    flat.draw(Canvas(), layout, (24, 24), "default", "classic", "active", 1, 0, 3, 3,
              region_background=background)
    assert text_colors == [color(expected), color(expected)]
    assert icons == [("mine", expected), ("clock", expected)]


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1., 1.5, 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_header_geometry(rows, columns, zoom):
    grid = measure_grid(rows, columns, "flat", 8, zoom)
    layout = region_layout(grid, "flat", effective_cell_size(8, zoom), zoom, remaining=-12, elapsed=1250)
    counter, timer = layout["mine_counter"], layout["timer"]
    width, height = layout["size"]
    assert layout["header"] == scaled_measurement(36, zoom)
    assert layout["icon_size"] == scaled_measurement(24, zoom)
    assert layout["icon_gap"] == scaled_measurement(6, zoom)
    assert counter[0] == scaled_measurement(12, zoom)
    assert width - timer[2] == scaled_measurement(12, zoom)
    assert timer[0] - counter[2] >= scaled_measurement(16, zoom)
    assert counter[1] == timer[1] == (layout["header"] - layout["icon_size"]) // 2
    assert layout["grid_origin"] == ((width - grid[0]) // 2, layout["header"])
    assert width == max(grid[0], layout["minimum_width"]) and height == layout["header"] + grid[1]
    assert all(type(v) is int for bounds in (counter, timer, layout["size"], layout["grid_origin"]) for v in bounds)
    assert layout["size"] == measure_game_region(rows, columns, "flat", 8, zoom, remaining=-12, elapsed=1250)


@pytest.mark.usefixtures("prepared_fonts")
def test_extended_timer_expands_and_grid_is_preserved():
    game = generate_game(rows=3, columns=3, mine_count=1, status="active", progress=.4,
                         elapsed_seconds=10000000, seed=42)
    grid, grid_meta = render_board(game, style="flat", cell_size=24)
    image, meta = render_game_region(game, style="flat", cell_size=24)
    expected = measure_game_region(3, 3, "flat", 24, remaining=1, elapsed=10000000)
    assert image.size == expected
    assert image.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    gx, gy = meta["grid_origin"]
    assert meta["cell_boxes"][0][0] == tuple(value + (gx if index % 2 == 0 else gy)
                                              for index, value in enumerate(grid_meta["cell_boxes"][0][0]))


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fitting_with_extended_timer():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.render import render_scene

    request = {
        "mode": "desktop", "seed": 7, "screen": {"width": 400, "height": 320},
        "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
        "wallpaper": {"category": "procedural", "seed": 2},
        "windows": [{"type": "minesweeper", "content": {
            "rows": 4, "columns": 5, "mine_count": 1, "status": "active",
            "progress": .01, "elapsed_seconds": 1250, "seed": 4,
            "appearance": {"style": "flat", "cell_size": 64, "zoom": 1.5},
        }}],
    }
    _, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    cell = board["resolved_cell_size"]
    assert cell < 64 and board["style_parameters"]["zoom"] == 1.5
    content = measure_game_region(4, 5, "flat", cell, 1.5, remaining=1, elapsed=1250)
    window, offset = window_geometry(content, style="modern")
    x, y, right, bottom = resolved["layout"][0]["box"]
    assert (right - x, bottom - y) == window
    assert board["boxes"]["game_region"] == (x + offset[0], y + offset[1],
                                               x + offset[0] + content[0], y + offset[1] + content[1])
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
