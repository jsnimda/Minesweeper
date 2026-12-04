"""Windows 7 panel gradient and recessed frame."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region
from synthetic_scenes.minesweeper.regions.windows7 import _draw_background, _draw_grid_frame, _draw_lighting
from synthetic_scenes.minesweeper.renderer import render_game_region


@pytest.mark.parametrize("theme,top,bottom", [
    ("blue", (212, 223, 230), (182, 196, 212)),
    ("green", (217, 229, 215), (184, 203, 181)),
])
def test_primary_gradient_endpoints(theme, top, bottom):
    surface = skia.Surface(100, 100)
    _draw_background(surface.getCanvas(), 100, 100, theme)
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((50, 0)) == pytest.approx(top, abs=2)
    assert image.getpixel((50, 99)) == pytest.approx(bottom, abs=2)


@pytest.mark.parametrize("theme,colors", [
    ("blue", ((186, 200, 213), (82, 103, 126), (23, 44, 73))),
    ("green", ((192, 206, 192), (96, 119, 96), (38, 61, 44))),
])
def test_grid_frame_layers(theme, colors):
    surface = skia.Surface(100, 100)
    surface.getCanvas().clear(skia.ColorWHITE)
    _draw_grid_frame(surface.getCanvas(), (20, 20), (60, 60), 1.0, theme)
    image = image_to_pillow(surface.makeImageSnapshot())
    for offset, expected in zip((3, 2, 1), colors):
        assert image.getpixel((50, 20 - offset)) == expected


@pytest.mark.parametrize("theme", ["blue", "green"])
def test_lighting_changes_background(theme):
    surface = skia.Surface(200, 100)
    _draw_background(surface.getCanvas(), 200, 100, theme)
    before = image_to_pillow(surface.makeImageSnapshot())
    _draw_lighting(surface.getCanvas(), 200, 100, theme)
    after = image_to_pillow(surface.makeImageSnapshot())
    assert before.getpixel((40, 50)) != after.getpixel((40, 50))
    assert before.getpixel((170, 50)) != after.getpixel((170, 50))


@pytest.mark.parametrize("zoom", [.75, 1.0, 1.5])
@pytest.mark.usefixtures("prepared_fonts")
def test_palette_override_preserves_panel_and_annotations(zoom):
    game = generate_game(rows=4, columns=5, mine_count=3, status="new", seed=42)
    image, metadata = render_game_region(game, style="windows7", cell_size=24, zoom=zoom)
    other, changed = render_game_region(game, style="windows7", cell_size=24, zoom=zoom,
                                        palette_override={"covered": "#6A9BD0", "revealed": "#D4D8E8"})
    assert image.size == other.size == measure_game_region(4, 5, "windows7", 24, zoom)
    assert metadata["boxes"] == changed["boxes"]
    assert metadata["cell_boxes"] == changed["cell_boxes"]
    assert image.getpixel((0, 0)) == other.getpixel((0, 0))
    for name in ("timer", "mine_counter"):
        assert image.crop(metadata["boxes"][name]).tobytes() == other.crop(changed["boxes"][name]).tobytes()
