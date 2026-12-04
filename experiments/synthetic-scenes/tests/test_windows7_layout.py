"""Windows 7 control spacing and pixel-aligned layout."""
import pytest

from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.usefixtures("prepared_fonts")
def test_windows7_spacing(rows, columns, zoom):
    grid = measure_grid(rows, columns, "windows7", 8, zoom)
    layout = region_layout(grid, "windows7", effective_cell_size(8, zoom), zoom)
    width, height = layout["size"]
    gx, gy = layout["grid_origin"]
    timer, counter = layout["timer"], layout["mine_counter"]
    frame = scaled_measurement(3, zoom)
    side = scaled_measurement(16, zoom)
    gap = scaled_measurement(6, zoom)
    assert all(type(value) is int for bounds in (layout["size"], layout["grid_origin"], timer, counter) for value in bounds)
    assert (width, height) == measure_game_region(rows, columns, "windows7", 8, zoom)
    assert gy - frame == side
    assert gx - frame >= side and width - gx - grid[0] - frame >= side
    assert timer[1] - (gy + grid[1] + frame) == gap
    assert height - timer[3] == scaled_measurement(8, zoom)
    assert timer[1::2] == counter[1::2]
    assert timer[2] + gap <= counter[0]
    assert timer[0] >= side and width - counter[2] >= side
    assert layout["icon_gap"] == scaled_measurement(5, zoom)
    if gx - frame >= side and 2 * (gx - frame + (timer[2] - timer[0])) + gap <= width:
        assert timer[0] == gx - frame


@pytest.mark.usefixtures("prepared_fonts")
def test_layout_is_independent_of_base_cell_size():
    first = region_layout((240, 240), "windows7", 24, 1.0)
    second = region_layout((240, 240), "windows7", 48, 1.0)
    assert first["icon_gap"] == second["icon_gap"] == 5
    assert first["timer"][3] - first["timer"][1] == second["timer"][3] - second["timer"][1]


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fitting_preserves_zoom_and_annotations():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.render import render_scene

    request = {
        "mode": "desktop", "seed": 7, "screen": {"width": 400, "height": 320},
        "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
        "wallpaper": {"category": "procedural", "seed": 2},
        "windows": [{"type": "minesweeper", "content": {
            "rows": 4, "columns": 5, "mine_count": 3, "status": "new",
            "progress": 0., "seed": 4,
            "appearance": {"style": "windows7", "cell_size": 64, "zoom": 1.5},
        }}],
    }
    _, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    placement = resolved["layout"][0]["box"]
    cell = board["resolved_cell_size"]
    assert cell < 64
    assert board["requested_zoom"] == board["style_parameters"]["zoom"] == 1.5
    content = measure_game_region(4, 5, "windows7", cell, 1.5)
    window, offset = window_geometry(content, style="modern")
    x, y, right, bottom = placement
    assert (right - x, bottom - y) == window
    assert board["boxes"]["game_region"] == (x + offset[0], y + offset[1],
                                               x + offset[0] + content[0],
                                               y + offset[1] + content[1])
    gx, gy = board["grid_origin"]
    size = effective_cell_size(cell, 1.5)
    assert board["cell_boxes"][0][0] == (gx, gy, gx + size, gy + size)
