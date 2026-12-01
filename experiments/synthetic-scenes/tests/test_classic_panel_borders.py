"""Classic UI border orientation, colors and sizing."""
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.controls import classic_bevel
from synthetic_scenes.minesweeper.geometry import region_layout


@pytest.mark.parametrize("sunken,top,left,bottom,right", [
    (False, (255, 255, 255), (255, 255, 255), (128, 128, 128), (128, 128, 128)),
    (True, (128, 128, 128), (128, 128, 128), (255, 255, 255), (255, 255, 255)),
])
def test_bevel_orientation(sunken, top, left, bottom, right):
    surface = skia.Surface(100, 100)
    classic_bevel(surface.getCanvas(), (0, 0, 100, 100), 6, "#BDBDBD", sunken=sunken)
    image = image_to_pillow(surface.makeImageSnapshot())
    assert image.getpixel((50, 2)) == top
    assert image.getpixel((2, 50)) == left
    assert image.getpixel((50, 97)) == bottom
    assert image.getpixel((97, 50)) == right
    assert image.getpixel((50, 50)) == (189, 189, 189)


def test_restart_outline_surrounds_all_edges():
    surface = skia.Surface(100, 100)
    classic_bevel(surface.getCanvas(), (0, 0, 100, 100), 10, "#C0C0C0", outline=4)
    image = image_to_pillow(surface.makeImageSnapshot())
    for point in ((50, 1), (1, 50), (50, 98), (98, 50)):
        assert image.getpixel(point) == (128, 128, 128)
    assert image.getpixel((50, 50)) == (192, 192, 192)


@pytest.mark.parametrize("zoom", [.5, .75, 1.0, 1.5, 2.0])
def test_ui_zoom_is_independent_of_cell_size(zoom):
    first = region_layout((240, 240), "classic", 24, zoom)
    second = region_layout((240, 240), "classic", 48, zoom)
    assert first == second
    assert first["zoom"] == zoom
    assert first["grid_frame_thickness"] == second["grid_frame_thickness"] == 4.5 * zoom
