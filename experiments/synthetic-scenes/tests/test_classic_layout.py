"""Classic panel spacing and control placement."""
import math

import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import (
    effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement,
)
from synthetic_scenes.minesweeper.renderer import render_game_region


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
def test_classic_layout_spacing(rows, columns, zoom):
    grid = measure_grid(rows, columns, "classic", 8, zoom)
    effective = effective_cell_size(8, zoom)
    layout = region_layout(grid, "classic", effective, zoom, remaining=-1250, elapsed=1250)
    counter, button, timer = (layout[name] for name in ("mine_counter", "reset_button", "timer"))
    panel = layout["header_box"]
    assert layout["size"] == measure_game_region(rows, columns, "classic", 8, zoom,
                                                   remaining=-1250, elapsed=1250)
    assert all(type(value) is int for bounds in (counter, button, timer, panel, layout["grid_origin"])
               for value in bounds)
    display_height = scaled_measurement(25, zoom)
    button_size = scaled_measurement(26, zoom)
    assert counter[3] - counter[1] == timer[3] - timer[1] == display_height
    assert button[2] - button[0] == button[3] - button[1] == button_size
    assert button[0] == (layout["size"][0] - button_size) // 2
    center_difference = (button_size - display_height) % 2 / 2
    assert abs((counter[1] + counter[3] - button[1] - button[3]) / 2) == center_difference
    assert counter[1:4:2] == timer[1:4:2]
    padding = scaled_measurement(3, zoom)
    frame = math.ceil(4.5 * zoom)
    assert counter[2] + padding <= button[0]
    assert button[2] + padding <= timer[0]
    assert counter[0] - panel[0] == panel[2] - timer[2] == frame + padding
    grid_frame_inset = math.ceil(4.5 * zoom)
    gx, gy = layout["grid_origin"]
    assert gy - grid_frame_inset - panel[3] == scaled_measurement(5, zoom)
    assert gx - grid_frame_inset >= panel[0]
    assert gx + grid[0] + grid_frame_inset <= panel[2]
    assert layout["size"][1] - (gy + grid[1] + grid_frame_inset) == panel[1]


@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.usefixtures("prepared_fonts")
def test_rendered_layout_annotations(zoom):
    game = generate_game(rows=3, columns=3, mine_count=1, status="active", progress=.4,
                         elapsed_seconds=1250, seed=42)
    image, meta = render_game_region(game, style="classic", cell_size=24, zoom=zoom)
    cell = effective_cell_size(24, zoom)
    grid = 3 * cell
    layout = region_layout((grid, grid), "classic", cell, zoom, elapsed=1250)
    assert image.size == layout["size"] == measure_game_region(3, 3, "classic", 24, zoom, elapsed=1250)
    assert all(meta["boxes"][key] == layout[key] for key in ("mine_counter", "timer", "reset_button"))
    gx, gy = layout["grid_origin"]
    assert all(type(value) is int for bounds in meta["boxes"].values() for value in bounds)
    assert meta["boxes"]["grid"] == (gx, gy, gx + grid, gy + grid)
    assert meta["cell_boxes"][0][0] == (gx, gy, gx + cell, gy + cell)
