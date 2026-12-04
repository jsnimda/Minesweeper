"""Microsoft face expressions and sidebar integration."""
import numpy as np
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region, region_layout, effective_cell_size
from synthetic_scenes.minesweeper.regions.microsoft_face import draw_face
from synthetic_scenes.minesweeper.renderer import render_game_region


def face_image(status, size=240):
    surface = skia.Surface(size, size)
    surface.getCanvas().clear(skia.ColorWHITE)
    draw_face(surface.getCanvas(), (0, 0, size, size), status)
    return image_to_pillow(surface.makeImageSnapshot())


def test_distinct_expressions_and_shared_surface():
    faces = {status: face_image(status) for status in ("new", "active", "won", "lost")}
    assert len({image.tobytes() for image in faces.values()}) == 4
    assert len({image.getpixel((120, 45)) for image in faces.values()}) == 1
    for image in faces.values():
        pixels = np.asarray(image)
        assert np.all(pixels[:7] == 255)
        assert np.all(pixels[-7:] == 255)
        assert np.all(pixels[:, :7] == 255)
        assert np.all(pixels[:, -7:] == 255)



def test_won_uses_stars_and_active_mouth():
    active = np.asarray(face_image("active"))
    won = np.asarray(face_image("won"))
    # Compare equivalent reference-space regions after the uniform transform.
    scale = (240 * 44 / 52) / 86
    def pixel(x, y):
        return round(120 + (x - 60) * scale), round(120 + (y - 60) * scale)

    left, top = pixel(30, 65)
    right, bottom = pixel(90, 98)
    assert np.array_equal(active[top:bottom, left:right], won[top:bottom, left:right])
    left, top = pixel(25, 30)
    right, bottom = pixel(95, 62)
    assert np.any(active[top:bottom, left:right] != won[top:bottom, left:right])
    for x in (39, 75):
        px, py = pixel(x, 43)
        assert tuple(won[py, px]) == (255, 235, 162)
    for x in (42, 78):
        px, py = pixel(x, 47)
        assert tuple(won[py, px]) == (154, 75, 18)


@pytest.mark.parametrize("status", ["new", "active", "won", "lost"])
@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
@pytest.mark.usefixtures("prepared_fonts")
def test_native_face_and_panel_geometry(status, zoom, monkeypatch):
    from synthetic_scenes.minesweeper.regions import microsoft

    calls = []
    original = microsoft.draw_face

    def capture(canvas, bounds, state):
        calls.append((bounds, state))
        return original(canvas, bounds, state)

    monkeypatch.setattr(microsoft, "draw_face", capture)
    game = generate_game(rows=3, columns=3, mine_count=1, status=status,
                         progress=0.0 if status == "new" else .4, seed=42)
    image, meta = render_game_region(game, style="microsoft", cell_size=24, zoom=zoom)
    params = meta["style_parameters"]
    grid_size = (meta["boxes"]["grid"][2] - meta["boxes"]["grid"][0],
                 meta["boxes"]["grid"][3] - meta["boxes"]["grid"][1])
    layout = region_layout(grid_size, "microsoft", effective_cell_size(24, zoom), zoom,
                           tile_gap=params["gap"])
    assert calls == [(layout["face_box"], status)]
    assert image.size == measure_game_region(3, 3, "microsoft", 24, zoom)
    assert meta["boxes"]["mine_counter"] == layout["mine_counter"]
    assert meta["boxes"]["timer"] == layout["timer"]
    assert "reset_button" not in meta["boxes"]
    face = layout["face_box"]
    assert 0 <= face[0] < face[2] <= image.width and 0 <= face[1] < face[3] <= image.height
    assert face_image(status, face[2] - face[0]).tobytes() == face_image(status, face[2] - face[0]).tobytes()


@pytest.mark.parametrize("style", ["classic", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_do_not_use_microsoft_face(style, monkeypatch):
    from synthetic_scenes.minesweeper.regions import microsoft

    def unexpected(*args, **kwargs):
        raise AssertionError("Microsoft face used by another style")

    monkeypatch.setattr(microsoft, "draw_face", unexpected)
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    image, meta = render_game_region(game, style=style, cell_size=24)
    measurement_options = {"remaining": 1} if style == "rounded" else {}
    assert image.size == measure_game_region(3, 3, style, 24, **measurement_options)
    assert meta["boxes"]["grid"][2] > meta["boxes"]["grid"][0]


def test_nominal_face_diameter_and_shadow_containment():
    image = face_image("new", 520)
    pixels = np.asarray(image)
    # Yellow face pixels near the center line avoid the white canvas and shadow.
    row = pixels[260]
    mask = (row[:, 0].astype(int) - row[:, 2].astype(int)) > 25
    xs = np.flatnonzero(mask)
    assert xs[-1] - xs[0] + 1 == pytest.approx(440, abs=6)
    assert np.all(pixels[:10] == 255)
    assert np.all(pixels[-10:] == 255)
    assert np.all(pixels[:, :10] == 255)
    assert np.all(pixels[:, -10:] == 255)
