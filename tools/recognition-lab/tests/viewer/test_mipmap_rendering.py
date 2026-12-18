import numpy as np
import pytest
import skia

from recognition_lab.viewer.sampling_image import SamplingImage


def render(resource, mode, scale, offset=.2):
    surface = skia.Surface(24, 24)
    canvas = surface.getCanvas()
    canvas.translate(offset, offset)
    canvas.scale(scale, scale)
    resource.draw(canvas, mode)
    return surface.makeImageSnapshot().toarray().copy()


def stripes(width=64, height=64):
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    pixels[:, ::2, :3] = 255
    return pixels


def test_actual_raster_mipmaps_and_reuse():
    pixels = stripes()
    original = pixels.copy()
    resource = SamplingImage(skia.Image.fromarray(pixels))
    direct = render(resource, 'bilinear', .3)
    mip = render(resource, 'mipmap', .3)
    assert np.ptp(direct[2, 2:12, 0]) > 100
    assert np.ptp(mip[2, 2:12, 0]) < 3
    assert np.allclose(mip[2, 2:12, 0], 127, atol=2)
    cached = resource._mipmapped
    assert cached.hasMipmaps()
    render(resource, 'mipmap', .35, .4)
    assert resource._mipmapped is cached
    assert np.array_equal(pixels, original)
    replacement = SamplingImage(skia.Image.fromarray(pixels.copy()))
    assert replacement._mipmapped is None
    render(replacement, 'mipmap', .3)
    assert replacement._mipmapped is not cached


def test_fractional_levels_and_boundary():
    pixels = np.zeros((64, 64, 4), dtype=np.uint8)
    pixels[:, :, 3] = 255
    pixels[:, ::4, :3] = 255
    resource = SamplingImage(skia.Image.fromarray(pixels))
    low = render(resource, 'mipmap', .4999)[2:10, 2:10, 0].astype(float)
    high = render(resource, 'mipmap', .5001)[2:10, 2:10, 0].astype(float)
    mid = render(resource, 'mipmap', .4)[2:10, 2:10, 0]
    assert np.max(np.abs(low - high)) < 20
    assert np.ptp(mid) < np.ptp(render(resource, 'bilinear', .4)[2:10, 2:10, 0])


@pytest.mark.parametrize('size', [(1, 1), (1, 9), (9, 1), (7, 9)])
def test_small_and_odd_images(size):
    pixels = stripes(*size)
    resource = SamplingImage(skia.Image.fromarray(pixels))
    for mode in ('nearest', 'bilinear', 'mipmap'):
        assert render(resource, mode, .3).shape == (24, 24, 4)
    assert np.array_equal(resource.image.toarray(), pixels)


def test_nearest_and_bilinear_differ():
    resource = SamplingImage(skia.Image.fromarray(stripes()))
    nearest = render(resource, 'nearest', .7)
    bilinear = render(resource, 'bilinear', .7)
    assert set(np.unique(nearest[2, 2:15, 0])) <= {0, 255}
    assert np.any((bilinear[2, 2:15, 0] > 0) & (bilinear[2, 2:15, 0] < 255))
