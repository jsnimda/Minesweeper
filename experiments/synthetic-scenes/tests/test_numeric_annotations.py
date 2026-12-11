"""Numeric display transcriptions and geometry follow the original drawing."""
from copy import deepcopy
import json
import math

from PIL import Image
import pytest

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.coordinates import transform_board, transform_box


STYLES = ("classic", "windows7", "microsoft", "google", "flat", "rounded")


def assert_transformed(before, after, sx=1., sy=1., dx=0., dy=0.):
    assert after["text"] == before["text"]
    assert after["value"] == before["value"]
    assert after["box"] == pytest.approx(transform_box(before["box"], sx, sy, dx, dy))
    for old, new in zip(before["characters"], after["characters"], strict=True):
        assert new["character"] == old["character"]
        assert new["index"] == old["index"]
        for name in ("slot_box", "ink_box"):
            if old[name] is None:
                assert new[name] is None
            else:
                assert new[name] == pytest.approx(transform_box(old[name], sx, sy, dx, dy))


def test_numeric_geometry_transform_and_capture():
    display = {
        "text": "11",
        "value": 11,
        "box": (2, 3, 18, 13),
        "characters": [
            {"character": "1", "index": 0, "slot_box": (4, 4, 9, 12),
             "ink_box": (5.25, 5, 7.75, 11)},
            {"character": "1", "index": 1, "slot_box": (9, 4, 14, 12),
             "ink_box": None},
        ],
    }
    board = {"boxes": {"mine_counter": display["box"]},
             "numeric_displays": {"mine_counter": display}}
    original = deepcopy(board)
    moved = transform_board(board, sx=1, sy=1, dx=3, dy=2)
    assert_transformed(display, moved["numeric_displays"]["mine_counter"], dx=3, dy=2)
    image, metadata = augment_scene(Image.new("RGB", (30, 20)), {"boards": [moved]}, resize_factor=.63)
    assert image.size == (19, 13)
    captured = metadata["boards"][0]
    assert_transformed(moved["numeric_displays"]["mine_counter"],
                       captured["numeric_displays"]["mine_counter"], sx=19/30, sy=13/20)
    assert captured["numeric_displays"]["mine_counter"]["box"] == captured["boxes"]["mine_counter"]
    assert board == original
    assert json.loads(json.dumps(captured))["numeric_displays"]["mine_counter"]["text"] == "11"
    assert "numeric_displays" not in transform_board({"boxes": {"grid": (0, 0, 1, 1)}})


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("remaining,elapsed", [(4, 0), (-2, 1250)])
@pytest.mark.parametrize("zoom", [.75, 1.25, 2.])
@pytest.mark.usefixtures("prepared_fonts")
def test_native_numeric_transcriptions(style, remaining, elapsed, zoom):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_board, render_game_region

    game = generate_game(rows=5, columns=6, mine_count=4, status="new", seed=42)
    # A controlled board with extra flags exercises negative counter formatting.
    if remaining < 0:
        game["status"] = "active"
        game["elapsed_seconds"] = elapsed
        game["flags"].flat[:6] = True
    image, metadata = render_game_region(game, style=style, cell_size=24, zoom=zoom, cell_details=False)
    displays = metadata["numeric_displays"]
    assert set(displays) == {"mine_counter", "timer"}
    displayed_elapsed = min(999, elapsed) if style in ("windows7", "google") else elapsed
    counter_text = str(remaining).zfill(3) if style == "classic" else str(remaining)
    if style in ("classic", "flat"):
        timer_text = str(elapsed).zfill(3)
    elif style in ("microsoft", "rounded"):
        minutes, seconds = divmod(elapsed, 60)
        timer_text = f"{minutes}:{seconds:02d}"
    else:
        timer_text = str(displayed_elapsed)
    for name, text, value in (("mine_counter", counter_text, remaining),
                              ("timer", timer_text, displayed_elapsed)):
        display = displays[name]
        assert display["text"] == text
        assert display["value"] == value
        assert display["box"] == metadata["boxes"][name]
        assert "".join(c["character"] for c in display["characters"]) == text
        previous = -math.inf
        for index, character in enumerate(display["characters"]):
            assert character["index"] == index
            left, top, right, bottom = character["slot_box"]
            assert previous <= left < right and top < bottom
            previous = right
            ix, iy, ir, ib = character["ink_box"]
            assert 0 <= ix < ir <= image.width and 0 <= iy < ib <= image.height
    _, grid = render_board(game, style=style, cell_size=24, zoom=zoom, cell_details=False)
    assert "numeric_displays" not in grid


@pytest.mark.parametrize("style", ["google", "flat"])
@pytest.mark.usefixtures("prepared_fonts")
def test_exterior_padding_translates_characters(style):
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=3, columns=4, mine_count=1, status="new", seed=42)
    base, before = render_game_region(game, style=style, zoom=1.25)
    padded, after = render_game_region(game, style=style, zoom=1.25, region_padding_scale=2.)
    offset = (padded.width - base.width) // 2
    assert padded.crop((offset, offset, offset + base.width, offset + base.height)).tobytes() == base.tobytes()
    for name, display in before["numeric_displays"].items():
        assert_transformed(display, after["numeric_displays"][name], dx=offset, dy=offset)
        assert after["numeric_displays"][name]["box"] == after["boxes"][name]


@pytest.mark.parametrize("style", ["classic", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_placement_translates_characters(style):
    from synthetic_scenes.render import render_scene

    request = {"mode": "game", "seed": 7, "windows": [{"type": "minesweeper", "content": {
        "rows": 4, "columns": 5, "mine_count": 3, "status": "new", "progress": 0.,
        "seed": 4, "appearance": {"style": style, "cell_size": 20},
    }}]}
    _, _, native = render_scene(request)
    request.update(mode="desktop", screen={"width": 640, "height": 480},
                   desktop={"shell": "taskbar", "style": "modern", "color_scheme": "light"},
                   wallpaper={"category": "procedural", "seed": 2})
    _, _, desktop = render_scene(request)
    before, after = native["boards"][0], desktop["boards"][0]
    dx, dy = after["boxes"]["game_region"][:2]
    for name, display in before["numeric_displays"].items():
        assert_transformed(display, after["numeric_displays"][name], dx=dx, dy=dy)
        assert after["numeric_displays"][name]["box"] == after["boxes"][name]


@pytest.mark.parametrize("text", ["111", "-05", "12:34"])
@pytest.mark.usefixtures("prepared_fonts")
def test_font_annotation_preserves_text_pixels(text):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.drawing import color, font_for
    from synthetic_scenes.minesweeper.numeric_annotations import draw_numeric_text

    font = font_for("Arimo", 48, False)
    original = skia.Surface(240, 80)
    annotated = skia.Surface(240, 80)
    for surface in (original, annotated):
        surface.getCanvas().clear(skia.ColorBLACK)
    original.getCanvas().drawString(text, 12.5, 60.25, font,
                                    skia.Paint(Color=color("#FFFFFF"), AntiAlias=True))
    display = draw_numeric_text(annotated.getCanvas(), text, 0, (0, 0, 240, 80),
                                12.5, 60.25, font, "#FFFFFF")
    assert image_to_pillow(original.makeImageSnapshot()).tobytes() == image_to_pillow(annotated.makeImageSnapshot()).tobytes()
    bounds = skia.Rect()
    font.measureText(text, bounds=bounds)
    ink = [c["ink_box"] for c in display["characters"]]
    assert (min(b[0] for b in ink), min(b[1] for b in ink),
            max(b[2] for b in ink), max(b[3] for b in ink)) == pytest.approx(
        (12.5 + bounds.left(), 60.25 + bounds.top(), 12.5 + bounds.right(), 60.25 + bounds.bottom()),
        abs=.01,
    )


def test_classic_ink_bounds_exclude_inactive_segments():
    import skia
    from synthetic_scenes.minesweeper.controls import _draw_digit

    surface = skia.Surface(104, 200)
    full = _draw_digit(surface.getCanvas(), "8", 0, 0, 104, 200)
    one = _draw_digit(surface.getCanvas(), "1", 0, 0, 104, 200)
    minus = _draw_digit(surface.getCanvas(), "-", 0, 0, 104, 200)
    assert full == (0, 0, 104, 200)
    assert one[0] > 0 and one[2] == 104
    assert 0 < minus[1] < minus[3] < 200


@pytest.mark.parametrize("height", [5., 11., 24., 48., 97.])
def test_classic_segment_thickness_and_middle_gaps(height):
    from synthetic_scenes.minesweeper.controls import _digit_segments

    width = .52 * height
    thickness = .27 * width
    gap = .018 * height
    segments = _digit_segments(3.25, 7.5, width, height)
    for index, points in enumerate(segments):
        axis = 1 if index in (0, 3, 6) else 0
        coordinates = [point[axis] for point in points]
        assert max(coordinates) - min(coordinates) == pytest.approx(thickness)

    # Adjacent vertical bars have a gap at the outside edge, and the
    # middle bar's diagonal ends are parallel to their facing ends.
    middle = segments[6]
    for upper, lower, outside_x in ((segments[5], segments[4], 3.25),
                                     (segments[1], segments[2], 3.25 + width)):
        upper_y = max(y for x, y in upper if x == outside_x)
        lower_y = min(y for x, y in lower if x == outside_x)
        assert lower_y - upper_y == pytest.approx(gap)

    for vertical, a, b, edge_indices in (
        (segments[5], middle[0], middle[1], (2, 3)),
        (segments[1], middle[2], middle[3], (1, 2)),
        (segments[4], middle[5], middle[0], (0, 1)),
        (segments[2], middle[3], middle[4], (0, 3)),
    ):
        dx, dy = b[0] - a[0], b[1] - a[1]
        for index in edge_indices:
            px, py = vertical[index]
            distance = abs(dx * (py - a[1]) - dy * (px - a[0])) / math.hypot(dx, dy)
            assert distance == pytest.approx(gap)
