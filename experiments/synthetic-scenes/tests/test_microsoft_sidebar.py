"""Microsoft sidebar measurement and annotation contracts."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, 1., 1.5, 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_sidebar_geometry(rows, columns, zoom):
    grid = measure_grid(rows, columns, "microsoft", 8, zoom)
    effective = effective_cell_size(8, zoom)
    layout = region_layout(grid, "microsoft", effective, zoom)
    pad = scaled_measurement(16, zoom)
    assert layout["board_width"] == grid[0] + 2 * pad
    assert layout["sidebar_width"] >= scaled_measurement(116, zoom)
    assert layout["size"][0] == layout["board_width"] + layout["sidebar_width"]
    face = scaled_measurement(52, zoom)
    row = scaled_measurement(26, zoom)
    minimum_height = (scaled_measurement(16, zoom) + face + scaled_measurement(12, zoom)
                      + 2 * row + scaled_measurement(6, zoom) + scaled_measurement(16, zoom))
    assert layout["size"][1] == max(grid[1] + 2 * pad, minimum_height)
    assert layout["grid_origin"] == (pad, (layout["size"][1] - grid[1]) // 2)
    assert layout["face_box"][1] == scaled_measurement(16, zoom)
    assert layout["mine_counter"][0] == layout["timer"][0] == layout["board_width"] + pad
    assert layout["timer"][1] - layout["mine_counter"][3] == scaled_measurement(6, zoom)
    assert layout["size"] == measure_game_region(rows, columns, "microsoft", 8, zoom)
    for name in ("face_box", "mine_counter", "timer"):
        assert all(type(v) is int for v in layout[name])
        assert layout[name][2] <= layout["size"][0] and layout[name][3] <= layout["size"][1]


@pytest.mark.usefixtures("prepared_fonts")
def test_long_values_expand_sidebar():
    baseline = region_layout((24, 24), "microsoft", 8)
    extended = region_layout((24, 24), "microsoft", 8, remaining=-123456789)
    assert extended["sidebar_width"] > baseline["sidebar_width"]
    assert extended["mine_counter"][2] <= extended["size"][0]


@pytest.mark.usefixtures("prepared_fonts")
def test_panel_preserves_standalone_grid_and_annotations():
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    grid, grid_metadata = render_board(game, style="microsoft", cell_size=24)
    image, metadata = render_game_region(game, style="microsoft", cell_size=24)
    gx, gy = metadata["grid_origin"]
    assert image.crop((gx + 6, gy + 6, gx + 18, gy + 18)).tobytes() == grid.crop((6, 6, 18, 18)).tobytes()
    assert metadata["cell_boxes"][0][0] == tuple(
        value + (gx if index % 2 == 0 else gy)
        for index, value in enumerate(grid_metadata["cell_boxes"][0][0])
    )
    assert "reset_button" not in metadata["boxes"]


@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_uses_separate_pill_layout():
    layout = region_layout((72, 72), "rounded", 24)
    assert layout["pill_height"] == 32
    assert layout["mine_counter"][1] == layout["timer"][1]
    assert layout["mine_counter"][2] < layout["timer"][0]


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_sidebar_fits_without_changing_zoom():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.render import render_scene

    request = {
        "mode": "desktop", "seed": 7, "screen": {"width": 640, "height": 480},
        "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
        "wallpaper": {"category": "procedural", "seed": 2},
        "windows": [{"type": "minesweeper", "content": {
            "rows": 4, "columns": 5, "mine_count": 3, "status": "new",
            "progress": 0., "seed": 4,
            "appearance": {"style": "microsoft", "cell_size": 64, "zoom": 1.5},
        }}],
    }
    _, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    x, y, right, bottom = resolved["layout"][0]["box"]
    cell = board["resolved_cell_size"]
    assert cell < 64
    assert board["style_parameters"]["zoom"] == 1.5
    content = measure_game_region(4, 5, "microsoft", cell, 1.5)
    window, offset = window_geometry(content, style="modern")
    assert (right - x, bottom - y) == window
    assert board["boxes"]["game_region"] == (x + offset[0], y + offset[1],
                                               x + offset[0] + content[0], y + offset[1] + content[1])
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
