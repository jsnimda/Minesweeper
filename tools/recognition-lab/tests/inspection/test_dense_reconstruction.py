import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.observation_planning import prepare_observations


@pytest.mark.parametrize('mode,box,scale,canvas,resized', [
    ('RGB', (2, 3, 13, 12), 1., (16, 16), (11, 9)),
    ('L', (-3, -2, 18, 13), .5, (16, 16), (10, 8)),
    ('RGBA', (-5, 2, 42, 23), .5, (8, 8), (24, 10)),
    ('RGB', (35, 23, 58, 36), 1., (16, 16), (23, 13)),
])
def test_prepares_live_pixels(mode, box, scale, canvas, resized):
    pixels = np.random.default_rng(29).integers(0, 256, (29, 43, 3), dtype=np.uint8)
    source = Image.fromarray(pixels).convert(mode)
    plan = prepare_observations(source, box, scale=scale, tile_size=canvas, overlap=2)
    assert plan.transform.resized_size == resized
    expected_crop = source.convert('RGB').crop(box).resize(resized, Image.Resampling.BILINEAR)
    if resized[0] > canvas[0]:
        assert plan.tiles[-1].box[0] > 0
    for tile in plan.tiles:
        expected = np.zeros((*canvas[::-1], 3), dtype=np.uint8)
        x0, y0, x1, y1 = tile.box
        expected[:y1-y0, :x1-x0] = np.asarray(expected_crop)[y0:y1, x0:x1]
        np.testing.assert_array_equal(tile.image, expected)
