import numpy as np
import pytest
import skia
from PIL import Image

from grid_geometry.preprocessing import ImageTransform
from grid_geometry.recognition.observation_planning import PreparedTile
from recognition_lab.inspection.dense_inspection import channel_image
from recognition_lab.inspection.observation_view import mask_image
from recognition_lab.viewer.contextual_evidence import ContextualEvidence


@pytest.fixture
def tile():
    # Scale X by 4/7 and Y by 3/8, with a nonzero tile origin and padding.
    image = Image.new('RGB', (5, 5), (250, 0, 250))
    image.paste((0, 200, 0), (0, 0, 3, 2))
    image.putpixel((1, 0), (200, 0, 0))
    known = np.zeros((5, 5), dtype=bool)
    known[:2, 1:3] = True
    return PreparedTile((1, 1, 4, 3), image, known,
                        ImageTransform((7, 8), (4, 3), (4, 3), (0, 0)),
                        (-2, -1, 5, 7))


@pytest.mark.parametrize('mode', ['input', 'mask', 'prediction'])
def test_fractional_context_renders_unpadded_tile_clipped_to_screenshot(tile, mode):
    fields = np.zeros((9, 5, 5), dtype=np.float32)
    fields[0, 0, 0] = -1
    fields[0, 0, 1] = 1
    image, unknown_rgb, adjacent_rgb = {
        'input': (tile.image, (0, 200, 0), (200, 0, 0)),
        'mask': (mask_image(tile), (0, 0, 0), (255, 255, 255)),
        'prediction': (channel_image(fields, 0), (0, 0, 255), (255, 0, 0)),
    }[mode]
    evidence = ContextualEvidence((6, 5), tile, image, dim_background=True)
    assert evidence.destination == pytest.approx((-.25, 5 / 3, 5, 7))
    assert evidence.image.size == (3, 2)

    surface = skia.Surface(48, 48)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    canvas.scale(8, 8)
    evidence.draw(canvas, 'nearest')
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    # Pixel centers probe both sides of fractional edges and the screenshot clip.
    assert tuple(pixels[12, 0, :3]) == (102, 102, 102)
    assert tuple(pixels[14, 0, :3]) == unknown_rgb
    assert tuple(pixels[14, 12, :3]) == adjacent_rgb
    assert tuple(pixels[14, 42, :3]) == (102, 102, 102)
    assert tuple(pixels[41, 10, :3]) == (255, 255, 255)

    point = evidence.inspect(0.5, 2.5)
    assert (point.x, point.y) == pytest.approx((3 / 7, 5 / 16))
    assert point.pixel == (0, 0) and not tile.known_mask[0, 0]
    assert evidence.inspect(1.5, 2.5).pixel == (1, 0)
    for x, y in ((-.1, 2), (0, 1.6), (5, 2), (1, 5)):
        assert evidence.inspect(x, y) is None


@pytest.mark.parametrize('mode, opacity, left, right', [
    *((mode, 0, (80, 120, 160), (160, 80, 120)) for mode in ('input', 'mask', 'prediction')),
    ('input', 50, (40, 160, 80), (180, 40, 60)),
    ('input', 100, (0, 200, 0), (200, 0, 0)),
    *((mode, 50, (40, 60, 80), (208, 168, 188)) for mode in ('mask', 'prediction')),
    *((mode, 100, (0, 0, 0), (255, 255, 255)) for mode in ('mask', 'prediction')),
])
@pytest.mark.parametrize('dim', [False, True])
def test_context_evidence_blends_with_screenshot_inside_fractional_footprint(tile, mode, opacity, left, right, dim):
    fields = np.zeros((9, 5, 5), dtype=np.float32)
    fields[5, 0, 1] = 1
    image = {'input': tile.image, 'mask': mask_image(tile), 'prediction': channel_image(fields, 5)}[mode]
    evidence = ContextualEvidence((6, 5), tile, image, evidence_opacity=opacity, dim_background=dim)
    surface = skia.Surface(48, 48)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    canvas.scale(8, 8)
    canvas.drawRect(skia.Rect.MakeWH(6, 5), skia.Paint(Color=0xff5078a0))
    canvas.drawRect(skia.Rect.MakeLTRB(1.5, 0, 6, 5), skia.Paint(Color=0xffa05078))
    before = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    evidence.draw(canvas, 'nearest')
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    assert tuple(pixels[12, 0, :3]) == ((32, 48, 64) if dim else (80, 120, 160))
    assert tuple(pixels[14, 0, :3]) == left
    assert tuple(pixels[14, 13, :3]) == right
    assert tuple(pixels[14, 42, :3]) == ((64, 32, 48) if dim else (160, 80, 120))
    assert tuple(pixels[41, 10, :3]) == (255, 255, 255)
    if not dim and opacity == 0:
        np.testing.assert_array_equal(pixels, before)
