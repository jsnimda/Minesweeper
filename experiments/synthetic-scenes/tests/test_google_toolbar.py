"""Google toolbar layout and panel annotations."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1., 1.5, 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_toolbar_layout(rows, columns, zoom):
    grid = measure_grid(rows, columns, "google", 8, zoom)
    layout = region_layout(grid, "google", effective_cell_size(8, zoom), zoom)
    counter, timer = layout["mine_counter"], layout["timer"]
    width, height = layout["size"]
    assert layout["header"] == scaled_measurement(40, zoom)
    assert layout["icon_size"] == scaled_measurement(28, zoom)
    assert layout["icon_gap"] == scaled_measurement(6, zoom)
    assert timer[0] - counter[2] == scaled_measurement(16, zoom)
    assert counter[1] == timer[1] == (layout["header"] - layout["icon_size"]) // 2
    assert counter[3] == timer[3] == counter[1] + layout["icon_size"]
    assert counter[0] == (width - (timer[2] - counter[0])) // 2
    assert layout["minimum_width"] == timer[2] - counter[0] + 2 * scaled_measurement(12, zoom)
    assert width == max(grid[0], layout["minimum_width"])
    assert layout["grid_origin"] == ((width - grid[0]) // 2, layout["header"])
    assert height == layout["header"] + grid[1]
    assert all(type(v) is int for bounds in (counter, timer, layout["size"], layout["grid_origin"]) for v in bounds)
    assert layout["size"] == measure_game_region(rows, columns, "google", 8, zoom)


@pytest.mark.usefixtures("prepared_fonts")
def test_long_counter_expands_toolbar_and_flat_keeps_selector():
    short = region_layout((24, 24), "google", 8)
    long = region_layout((24, 24), "google", 8, remaining=-123456789)
    assert long["size"][0] > short["size"][0]
    assert long["mine_counter"][2] <= long["timer"][0]
    flat = region_layout((24, 24), "flat", 8)
    assert "selector" not in flat and "utility_x" not in flat
    assert flat["header"] == 36


@pytest.mark.usefixtures("prepared_fonts")
def test_measurement_uses_displayed_value_at_combined_scale():
    zoom = 1.5 * 1.25
    grid = measure_grid(4, 5, "google", 17, zoom)
    size = effective_cell_size(17, zoom)
    two = region_layout(grid, "google", size, zoom, remaining=2)
    assert two["size"] == measure_game_region(4, 5, "google", 17, zoom, remaining=2)


@pytest.mark.usefixtures("prepared_fonts")
def test_timer_capacity_and_saturation_have_identical_layouts():
    layouts = [region_layout((24, 24), "google", 8, elapsed=value)
               for value in (0, 999, 10**20)]
    assert layouts[1] == layouts[2]
    assert layouts[0]["timer"][2] - layouts[0]["timer"][0] < layouts[1]["timer"][2] - layouts[1]["timer"][0]


@pytest.mark.parametrize("remaining,elapsed,expected", [(1, 0, ("1", "0")), (-12, 128, ("-12", "128")), (999, 3600, ("999", "999"))])
@pytest.mark.usefixtures("prepared_fonts")
def test_numeric_ink_starts_after_each_icon_gap(monkeypatch, remaining, elapsed, expected):
    import skia
    from synthetic_scenes.minesweeper.regions import google

    captured = []

    class Canvas:
        def clear(self, *args):
            pass

        def drawString(self, value, x, y, font, paint):
            bounds = skia.Rect()
            font.measureText(value, bounds=bounds)
            captured.append((value, x + bounds.left(), paint.getColor()))

    monkeypatch.setattr(google, "draw_icon", lambda *args, **kwargs: None)
    layout = region_layout((24, 24), "google", 8, remaining=remaining, elapsed=elapsed)
    google.draw(Canvas(), layout, (24, 24), "default", "classic", "active", remaining, elapsed, 3, 3)
    for (value, left, ink), name, expected_value in zip(captured, ("mine_counter", "timer"), expected):
        assert value == expected_value
        assert ink == skia.ColorWHITE
        assert left == pytest.approx(layout[name][0] + layout["icon_size"] + layout["icon_gap"])


@pytest.mark.parametrize("background,expected", [(None, "#FFFFFF"), ("#ffffff", "#000000"),
                                                 ("#101010", "#FFFFFF")])
@pytest.mark.usefixtures("prepared_fonts")
def test_toolbar_foreground_and_colored_icons(monkeypatch, background, expected):
    from synthetic_scenes.minesweeper.drawing import color
    from synthetic_scenes.minesweeper.regions import google

    captured = []
    icons = []

    class Canvas:
        def clear(self, *args):
            pass

        def drawString(self, value, x, y, font, paint):
            captured.append(paint.getColor())

    monkeypatch.setattr(google, "draw_icon", lambda canvas, bounds, kind: icons.append(kind))
    layout = region_layout((24, 24), "google", 8)
    google.draw(Canvas(), layout, (24, 24), "default", "classic", "active", 1, 0, 3, 3,
                region_background=background)
    assert captured == [color(expected), color(expected)]
    assert icons == ["flag", "stopwatch"]


@pytest.mark.parametrize("background", [None, "#ffffff"])
@pytest.mark.usefixtures("prepared_fonts")
def test_colored_icons_remain_visible_in_toolbar(background):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    image, metadata = render_game_region(game, style="google", cell_size=24, zoom=5,
                                         region_background=background)
    for name, expected in (("mine_counter", (244, 81, 30)), ("timer", (251, 192, 45))):
        x, y, _, bottom = metadata["boxes"][name]
        icon = image.crop((x, y, x + bottom - y, bottom)).convert("RGB")
        assert expected in icon.getdata()


@pytest.mark.usefixtures("prepared_fonts")
def test_panel_grid_and_annotations():
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    grid, grid_meta = render_board(game, style="google", cell_size=24)
    image, meta = render_game_region(game, style="google", cell_size=24)
    layout = region_layout(grid.size, "google", 24, remaining=1)
    assert image.size == measure_game_region(3, 3, "google", 24, remaining=1) == layout["size"]
    assert meta["boxes"]["mine_counter"] == layout["mine_counter"]
    assert meta["boxes"]["timer"] == layout["timer"]
    assert image.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    gx, gy = layout["grid_origin"]
    assert meta["cell_boxes"][0][0] == tuple(v + (gx if i % 2 == 0 else gy)
                                               for i, v in enumerate(grid_meta["cell_boxes"][0][0]))


@pytest.mark.usefixtures("prepared_fonts")
def test_board_palette_does_not_change_toolbar():
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    default, metadata = render_game_region(game, style="google", cell_size=24)
    custom, custom_metadata = render_game_region(
        game, style="google", cell_size=24,
        palette_override={"covered": "#36485B", "revealed": "#7C8A94"},
    )
    assert metadata["boxes"] == custom_metadata["boxes"]
    header = metadata["boxes"]["grid"][1]
    assert default.crop((0, 0, default.width, header)).tobytes() == custom.crop(
        (0, 0, custom.width, header)
    ).tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fitting_with_saturated_timer():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.render import render_scene

    request = {
        "mode": "desktop", "seed": 7, "screen": {"width": 400, "height": 320},
        "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
        "wallpaper": {"category": "procedural", "seed": 2},
        "windows": [{"type": "minesweeper", "content": {
            "rows": 4, "columns": 5, "mine_count": 1, "status": "active",
            "progress": .01, "seed": 4, "elapsed_seconds": 3600,
            "appearance": {"style": "google", "cell_size": 64, "zoom": 1.5},
        }}],
    }
    _, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    cell = board["resolved_cell_size"]
    assert cell < 64 and board["style_parameters"]["zoom"] == 1.5
    # With one mine and 1% progress the generated flag budget is zero.
    content = measure_game_region(4, 5, "google", cell, 1.5, remaining=1, elapsed=3600)
    window, offset = window_geometry(content, style="modern")
    x, y, right, bottom = resolved["layout"][0]["box"]
    assert (right - x, bottom - y) == window
    assert board["boxes"]["game_region"] == (x + offset[0], y + offset[1],
                                               x + offset[0] + content[0], y + offset[1] + content[1])
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
