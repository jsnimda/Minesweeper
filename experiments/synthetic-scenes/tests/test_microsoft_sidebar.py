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
    assert layout["sidebar_width"] == max(
        scaled_measurement(116, zoom), layout["mine_counter"][2] - layout["mine_counter"][0] + 2 * pad)
    assert layout["size"][0] == layout["board_width"] + layout["sidebar_width"]
    row = scaled_measurement(26, zoom)
    minimum_height = (scaled_measurement(16, zoom) + 2 * row
                      + scaled_measurement(6, zoom) + scaled_measurement(16, zoom))
    assert layout["size"][1] == max(grid[1] + 2 * pad, minimum_height)
    assert layout["grid_origin"] == (pad, (layout["size"][1] - grid[1]) // 2)
    assert "face_box" not in layout
    assert layout["mine_counter"][1] == scaled_measurement(16, zoom)
    assert layout["mine_counter"][0] == layout["timer"][0] == layout["board_width"] + pad
    assert layout["timer"][1] - layout["mine_counter"][3] == scaled_measurement(6, zoom)
    assert layout["size"] == measure_game_region(rows, columns, "microsoft", 8, zoom)
    for name in ("mine_counter", "timer"):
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
    assert board["boxes"]["game_content"] == tuple((min if i < 2 else max)(board["boxes"][name][i] for name in ("grid", "mine_counter", "timer")) for i in range(4))
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
    grid = measure_grid(4, 5, "microsoft", cell, 1.5)
    local = region_layout(grid, "microsoft", size, 1.5, tile_gap=board["style_parameters"]["gap"],
                          remaining=3)
    content_x, content_y = x + offset[0], y + offset[1]
    assert board["grid_origin"] == (content_x + local["grid_origin"][0],
                                    content_y + local["grid_origin"][1])
    for name in ("mine_counter", "timer"):
        assert board["boxes"][name] == tuple(
            value + (content_x if index % 2 == 0 else content_y)
            for index, value in enumerate(local[name]))
    assert "reset_button" not in board["boxes"]


@pytest.mark.parametrize("status", ["new", "active", "won", "lost"])
@pytest.mark.parametrize("zoom", [.5, .75, 1., 1.5, 2.])
@pytest.mark.parametrize("scale", [.5, 1., 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_sidebar_layout_and_annotations_at_zoom_and_padding(status, zoom, scale):
    game = generate_game(rows=3, columns=3, mine_count=1, status=status,
                         progress=0.0 if status == "new" else .4, seed=42)
    remaining = int((game["board"] == -1).sum() - game["flags"].sum())
    image, metadata = render_game_region(game, style="microsoft", cell_size=24, zoom=zoom,
                                          region_padding_scale=scale)
    grid = measure_grid(3, 3, "microsoft", 24, zoom)
    params = metadata["style_parameters"]
    layout = region_layout(grid, "microsoft", params["cell_size"], zoom,
                           tile_gap=params["gap"], remaining=remaining,
                           region_padding_scale=scale)
    assert image.size == layout["size"] == measure_game_region(
        3, 3, "microsoft", 24, zoom, remaining=remaining, region_padding_scale=scale)
    assert "face_box" not in layout and "reset_button" not in metadata["boxes"]
    assert metadata["grid_origin"] == layout["grid_origin"]
    for name in ("mine_counter", "timer"):
        assert metadata["boxes"][name] == layout[name]
    boxes = [metadata["boxes"][name] for name in ("grid", "mine_counter", "timer")]
    assert metadata["boxes"]["game_content"] == tuple(
        (min if index < 2 else max)(box[index] for box in boxes) for index in range(4))
    gx, gy = metadata["grid_origin"]
    size = params["cell_size"]
    assert metadata["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
