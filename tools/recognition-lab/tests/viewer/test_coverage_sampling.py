import numpy as np
import pytest
import skia

from recognition_lab.viewer.sampling_image import SamplingImage


def reference(source, scale, offset, width=16, height=16):
    result = np.zeros((height, width, 4), dtype=float)
    for y in range(height):
        for x in range(width):
            for sy in range(source.shape[0]):
                for sx in range(source.shape[1]):
                    dx = max(0, min(x + 1, offset[0] + (sx + 1) * scale) - max(x, offset[0] + sx * scale))
                    dy = max(0, min(y + 1, offset[1] + (sy + 1) * scale) - max(y, offset[1] + sy * scale))
                    result[y, x] += source[sy, sx] * (dx * dy)
    return result


def draw(source, scale, offset=(0, 0), mode='antialiased_nearest', clip=None):
    resource = SamplingImage(skia.Image.fromarray(source.copy()))
    surface = skia.Surface(16, 16)
    canvas = surface.getCanvas()
    if clip:
        canvas.clipRect(skia.Rect.MakeLTRB(*clip))
    canvas.translate(*offset)
    canvas.scale(scale, scale)
    resource.draw(canvas, mode)
    return surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType, alphaType=skia.AlphaType.kPremul_AlphaType), resource


@pytest.mark.parametrize('scale,offset', [(1, (0, 0)), (1.5, (0, 0)), (2, (0, 0)),
    (3, (0, 0)), (1.25, (.3, .6)), (2.5, (.25, .4)), (2, (.4, .2))])
def test_coverage_matches_area_reference(scale, offset):
    source = np.array([[[255, 0, 0, 255], [0, 255, 0, 255]],
                       [[0, 0, 255, 255], [255, 255, 255, 255]]], dtype=np.uint8)
    original = source.copy()
    actual, resource = draw(source, scale, offset)
    expected = reference(source, scale, offset)
    assert np.max(np.abs(actual.astype(float) - expected)) <= 3
    assert np.array_equal(source, original)
    cached = resource._coverage_source
    surface = skia.Surface(16, 16)
    surface.getCanvas().scale(scale, scale)
    resource.draw(surface.getCanvas(), 'antialiased_nearest')
    assert resource._coverage_source is cached


def test_coverage_differs_from_bilinear_and_nearest():
    source = np.array([[[255, 255, 255, 255], [0, 0, 0, 255],
                        [255, 255, 255, 255], [0, 0, 0, 255]]], dtype=np.uint8)
    coverage, _ = draw(source, 1.5)
    linear, _ = draw(source, 1.5, mode='bilinear')
    nearest, _ = draw(source, 1.5, mode='nearest')
    assert np.allclose(coverage[0, :6, 0], [255, 128, 0, 255, 128, 0], atol=1)
    assert not np.array_equal(coverage[0, :6], linear[0, :6])
    assert not np.array_equal(coverage[0, :6], nearest[0, :6])


@pytest.mark.parametrize('shape', [(1, 1), (1, 3), (3, 1)])
def test_edges_and_clipping(shape):
    source = np.full((*shape, 4), 255, dtype=np.uint8)
    actual, _ = draw(source, 2.5, (.3, .4), clip=(1, 1, 8, 8))
    expected = reference(source, 2.5, (.3, .4))
    expected[:1] = 0
    expected[:, :1] = 0
    expected[8:] = 0
    expected[:, 8:] = 0
    assert np.max(np.abs(actual.astype(float) - expected)) <= 3
