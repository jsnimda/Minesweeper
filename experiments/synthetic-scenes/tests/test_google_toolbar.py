"""Google toolbar layout and panel annotations."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import effective_cell_size, measure_game_region, measure_grid, region_layout, scaled_measurement
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("rows,columns", [(3, 3), (5, 20), (20, 5), (9, 9), (16, 30), (60, 100)])
@pytest.mark.parametrize("zoom", [.5, .75, 1., 1.5, 2.])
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


def test_long_counter_expands_toolbar_and_flat_keeps_selector():
    short = region_layout((24, 24), "google", 8)
    long = region_layout((24, 24), "google", 8, remaining=-123456789)
    assert long["size"][0] > short["size"][0]
    assert long["mine_counter"][2] <= long["timer"][0]
    flat = region_layout((24, 24), "flat", 8)
    assert "selector" in flat and "utility_x" in flat
    assert flat["header"] == 29


def test_measurement_uses_displayed_value_at_combined_scale():
    zoom = 1.5 * 1.25
    grid = measure_grid(4, 5, "google", 17, zoom)
    size = effective_cell_size(17, zoom)
    two = region_layout(grid, "google", size, zoom, remaining=2)
    assert two["size"] == measure_game_region(4, 5, "google", 17, zoom, remaining=2)


def test_timer_capacity_and_saturation_have_identical_layouts():
    layouts = [region_layout((24, 24), "google", 8, elapsed=value)
               for value in (0, 999, 10**20)]
    assert layouts[1] == layouts[2]
    assert layouts[0]["timer"][2] - layouts[0]["timer"][0] < layouts[1]["timer"][2] - layouts[1]["timer"][0]


def test_numeric_ink_starts_after_each_icon_gap(monkeypatch):
    import skia
    from synthetic_scenes.minesweeper.regions import google

    captured = []

    class Canvas:
        def clear(self, *args):
            pass

        def drawString(self, value, x, y, font, paint):
            bounds = skia.Rect()
            font.measureText(value, bounds=bounds)
            captured.append((value, x + bounds.left()))

    monkeypatch.setattr(google, "draw_flag", lambda *args, **kwargs: None)
    monkeypatch.setattr(google, "clock", lambda *args, **kwargs: None)
    layout = region_layout((24, 24), "google", 8, remaining=1, elapsed=0)
    google.draw(Canvas(), layout, (24, 24), "default", "classic", "new", 1, 0, 3, 3)
    for (value, left), name in zip(captured, ("mine_counter", "timer")):
        assert value in ("1", "0")
        assert left == pytest.approx(layout[name][0] + layout["icon_size"] + layout["icon_gap"])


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
