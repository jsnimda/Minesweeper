"""Classic display formatting, geometry, and placement contracts."""
from math import ceil

import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.controls import (
    _display_geometry, _display_text, _display_width, _draw_digit, digital,
)
from synthetic_scenes.minesweeper.geometry import measure_game_region, region_layout
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes.minesweeper.styles.classic import THEMES
from synthetic_scenes.render import render_scene


@pytest.mark.parametrize("character,active", [
    ("0", "012345"), ("1", "12"), ("2", "01643"), ("3", "01236"),
    ("4", "1256"), ("5", "02356"), ("6", "023456"), ("7", "012"),
    ("8", "0123456"), ("9", "012356"), ("-", "6"),
])
def test_segment_activation(character, active):
    surface = skia.Surface(104, 200)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorBLACK)
    _draw_digit(canvas, character, 0, 0, 104, 200)
    image = image_to_pillow(surface.makeImageSnapshot()).convert("RGB")
    points = [(52, 14), (90, 50), (90, 150), (52, 186),
              (14, 150), (14, 50), (52, 100)]
    for segment, (x, y) in enumerate(points):
        assert image.getpixel((x, y))[0] == (255 if str(segment) in active else 80)


@pytest.mark.parametrize("value,expected", [
    (0, "000"), (8, "008"), (10, "010"), (125, "125"),
    (-5, "-05"), (-25, "-25"), (1250, "1250"), (-125, "-125"),
])
def test_formatting(value, expected):
    assert _display_text(value) == expected


@pytest.mark.parametrize("value", [0, -5, 1250, -125])
def test_display_measurement(value):
    height = 100
    slots = len(_display_text(value))
    width = ceil(_display_width(height, slots))
    surface = skia.Surface(width, height)
    digital(surface.getCanvas(), (0, 0, width, height), value, slots, THEMES["default"])
    assert surface.width() == width
    assert _display_width(height, slots) <= width
    assert _display_width(height, slots + 1) > width


@pytest.mark.parametrize("original_height", [25, 50, 100, 200])
@pytest.mark.parametrize("value", [8, -25, 1250, -125])
def test_padded_display_geometry_and_background(original_height, value):
    height = original_height
    slots = len(_display_text(value))
    border, digit_height, digit_width, padding, group_width = _display_geometry(height, slots)
    assert border == 1.5
    assert digit_height == pytest.approx((original_height - 2 * border) / 1.08)
    assert digit_width == pytest.approx(.52 * digit_height)
    assert padding == pytest.approx(.04 * digit_height)
    assert _display_width(height, slots) == pytest.approx(2 * (border + padding) + group_width)

    width = ceil(_display_width(height, slots))
    surface = skia.Surface(width, ceil(height))
    digital(surface.getCanvas(), (0, 0, width, height), value, slots, THEMES["default"])
    image = image_to_pillow(surface.makeImageSnapshot()).convert("RGB")
    # At large enough sizes each margin contains a fully covered background pixel.
    if original_height >= 100:
        group_left = (width - group_width) / 2
        center_x = round(width / 2)
        center_y = round(height / 2)
        points = [
            (center_x, int(border + padding / 2)),
            (center_x, int(height - border - padding / 2)),
            (int((border + group_left) / 2), center_y),
            (int((group_left + group_width + width - border) / 2), center_y),
        ]
        for point in points:
            assert image.getpixel(point) == (8, 0, 0)


@pytest.mark.usefixtures("prepared_fonts")
def test_large_timer_panel_and_annotations():
    game = generate_game(rows=2, columns=3, mine_count=1, status="active", seed=4,
                         progress=.4, elapsed_seconds=1250)
    grid, grid_meta = render_board(game, style="classic", cell_size=24)
    panel, meta = render_game_region(game, style="classic", cell_size=24)
    layout = region_layout(grid.size, "classic", 24, elapsed=1250)
    assert panel.size == measure_game_region(2, 3, "classic", 24, elapsed=1250) == layout["size"]
    gx, gy = layout["grid_origin"]
    assert panel.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    assert meta["cell_boxes"][0][0] == tuple(v + (gx if i % 2 == 0 else gy)
                                              for i, v in enumerate(grid_meta["cell_boxes"][0][0]))
    assert layout["timer"][2] - layout["timer"][0] >= _display_width(
        layout["timer"][3] - layout["timer"][1], 4)


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_planning_with_large_timer():
    request = {"mode": "desktop", "seed": 7, "screen": {"width": 640, "height": 480},
               "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
               "wallpaper": {"category": "procedural", "seed": 2},
               "windows": [{"type": "minesweeper", "content": {
                   "rows": 2, "columns": 3, "mine_count": 1, "status": "active",
                   "progress": .4, "seed": 4, "elapsed_seconds": 1250,
                   "appearance": {"style": "classic", "cell_size": 24}}}]}
    image, resolved, annotations = render_scene(request, details=["scene", "cell"])
    board = annotations["boards"][0]
    x, y, right, bottom = board["boxes"]["game_region"]
    assert (right - x, bottom - y) == measure_game_region(
        2, 3, "classic", board["resolved_cell_size"], elapsed=1250)
    assert 0 <= x < right <= image.width and 0 <= y < bottom <= image.height
    assert board["boxes"]["grid"][:2] == board["grid_origin"]
    assert resolved["layout"][0]["box"][0] <= x


@pytest.mark.parametrize("text,value", [("037", 37), ("-05", -5), ("12:34", 754), ("11:11", 671)])
@pytest.mark.parametrize("slant", [-5., 0., 15.])
def test_custom_digital_text_annotations(text, value, slant):
    from synthetic_scenes.minesweeper.controls import digital_text
    from synthetic_scenes.minesweeper.seven_segment import SevenSegmentGeometry, display_width

    geometry = SevenSegmentGeometry(.65, .21, .012, .30, slant)
    height = 48
    width = ceil(display_width(height, text, geometry=geometry))
    surface = skia.Surface(width, height)
    display = digital_text(surface.getCanvas(), (0, 0, width, height), text, value,
                           THEMES["default"], geometry=geometry)
    assert display["text"] == text and display["value"] == value
    assert "".join(c["character"] for c in display["characters"]) == text
    image = image_to_pillow(surface.makeImageSnapshot()).convert("RGB")
    previous = 0.
    for index, character in enumerate(display["characters"]):
        assert character["index"] == index
        x, y, r, b = character["slot_box"]
        ix, iy, ir, ib = character["ink_box"]
        assert previous <= x < r <= width and 0 <= y < b <= height
        assert x - 1e-9 <= ix < ir <= r + 1e-9 and y <= iy < ib <= b
        assert any(pixel[0] > 180 for pixel in image.crop((int(ix), int(iy), ceil(ir), ceil(ib))).getdata())
        previous = r


def test_digital_text_rejects_undersized_box():
    from synthetic_scenes.minesweeper.controls import digital_text

    surface = skia.Surface(10, 48)
    with pytest.raises(ValueError, match="too narrow"):
        digital_text(surface.getCanvas(), (0, 0, 10, 48), "12:34", 754, THEMES["default"])
