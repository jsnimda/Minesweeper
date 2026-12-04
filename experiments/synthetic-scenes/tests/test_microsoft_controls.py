"""Microsoft sidebar formatting and control contracts."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.fonts import resolved_weight
from synthetic_scenes.minesweeper.geometry import measure_game_region, region_layout
from synthetic_scenes.minesweeper.regions.microsoft_controls import draw_icon, format_timer, numeric_font
from synthetic_scenes.minesweeper.renderer import render_game_region


@pytest.mark.parametrize("seconds,expected", [(0, "0:00"), (5, "0:05"), (59, "0:59"),
    (60, "1:00"), (65, "1:05"), (599, "9:59"), (999, "16:39"), (3600, "60:00")])
def test_timer_format(seconds, expected):
    assert format_timer(seconds) == expected


@pytest.mark.usefixtures("prepared_fonts")
def test_arimo_regular():
    assert resolved_weight(numeric_font(1).getTypeface()) == 400


@pytest.mark.parametrize("background", ["#20212B", "#447755"])
def test_mine_cutout_preserves_background(background):
    from synthetic_scenes.minesweeper.drawing import color
    surface = skia.Surface(120, 120)
    surface.getCanvas().clear(color(background))
    draw_icon(surface.getCanvas(), (0, 0, 120, 120), "mine")
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((49, 49)) == tuple(bytes.fromhex(background[1:]))
    assert image.getpixel((60, 60)) == (255, 255, 255)
    assert image.getpixel((60, 25)) == (255, 255, 255)


@pytest.mark.usefixtures("prepared_fonts")
def test_long_timer_expands_and_matches_measurement():
    game = generate_game(rows=3, columns=3, mine_count=1, status="active", progress=.4,
                         elapsed_seconds=36000000, seed=42)
    image, meta = render_game_region(game, style="microsoft", cell_size=24)
    grid = (meta["boxes"]["grid"][2] - meta["boxes"]["grid"][0],
            meta["boxes"]["grid"][3] - meta["boxes"]["grid"][1])
    layout = region_layout(grid, "microsoft", 24, elapsed=36000000)
    baseline = region_layout(grid, "microsoft", 24)
    assert layout["sidebar_width"] > baseline["sidebar_width"]
    assert image.size == measure_game_region(3, 3, "microsoft", 24, elapsed=36000000)
    assert meta["boxes"]["timer"] == layout["timer"]
    assert layout["timer"][0] == layout["mine_counter"][0]
    assert layout["timer"][2] <= image.width
