"""Direct capture augmentation and spatial annotation alignment."""
from copy import deepcopy
from io import BytesIO

from PIL import Image, ImageEnhance, ImageFilter
import pytest

from synthetic_scenes.augmentation import adjust_image, augment_scene


def test_adjustment_order_and_jpeg():
    image = Image.new('RGB', (8, 6), '#abcdef')
    result = adjust_image(image, blur=.3, brightness=.8, contrast=1.1, jpeg_quality=85)
    expected = ImageEnhance.Contrast(ImageEnhance.Brightness(
        image.filter(ImageFilter.GaussianBlur(.3))).enhance(.8)).enhance(1.1)
    data = BytesIO()
    expected.save(data, format='JPEG', quality=85)
    data.seek(0)
    with Image.open(data) as decoded:
        assert result.tobytes() == decoded.convert('RGB').tobytes()

@pytest.mark.parametrize('kwargs', [
    {'resize_factor': float('nan')}, {'resize_factor': True}, {'blur': float('inf')},
    {'brightness': -1}, {'contrast': True}, {'jpeg_quality': 75.0},
    {'jpeg_quality': True}, {'resampling': 'LANCZOS'},
])

def test_invalid_direct_augmentation_is_rejected(kwargs):
    with pytest.raises(ValueError):
        augment_scene(Image.new('RGB', (4, 4)), {'boards': []}, **kwargs)

@pytest.mark.parametrize('kwargs', [{'blur': float('nan')}, {'brightness': True},
                                    {'contrast': -1}, {'jpeg_quality': 90.0}])

def test_invalid_direct_adjustment_is_rejected(kwargs):
    with pytest.raises(ValueError):
        adjust_image(Image.new('RGB', (4, 4)), **kwargs)

def test_resize_transforms_fractional_edges_without_cell_boxes():
    image = Image.new('RGB', (30, 20))
    metadata = {'size': image.size, 'boards': [{'board_id': 'same', 'boxes': {'grid': (3, 4, 24, 14)},
                'x_edges': [3, 13.5, 24], 'y_edges': [4, 14], 'grid_origin': (3, 4),
                'window_box': (1, 2, 29, 19)}]}
    before = deepcopy(metadata)
    result, transformed = augment_scene(image, metadata, resize_factor=.63)
    board = transformed['boards'][0]
    sx, sy = 19 / 30, 13 / 20
    assert result.size == (19, 13) and transformed['size'] == result.size
    assert board['board_id'] == 'same'
    assert board['boxes']['grid'] == pytest.approx((3*sx, 4*sy, 24*sx, 14*sy))
    assert board['x_edges'] == pytest.approx([3*sx, 13.5*sx, 24*sx])
    assert board['y_edges'] == pytest.approx([4*sy, 14*sy])
    assert board['window_box'] == pytest.approx((sx, 2*sy, 29*sx, 19*sy))
    assert board['grid_origin'] == pytest.approx((3*sx, 4*sy))
    assert transformed['augmentations'][-1]['actual_scale'] == (sx, sy)
    assert metadata == before


@pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic", "lanczos"])
@pytest.mark.parametrize("size", [(37, 19), (155, 103)])
def test_pillow_pixel_equivalence(method, size):
    from synthetic_scenes.augmentation import resize_image

    image = Image.frombytes("RGB", (101, 67), bytes(i % 251 for i in range(101 * 67 * 3)))
    old = image.resize(size, Image.Resampling[method.upper()])
    assert resize_image(image, size, method).tobytes() == old.tobytes()


@pytest.mark.parametrize("size", [(63, 42), (38, 25)])
def test_mipmap_pixels(size, monkeypatch):
    import numpy as np
    import skia
    from synthetic_scenes import augmentation

    chart = Image.new("RGB", (101, 67))
    for x, y, color in [(0, 0, "red"), (50, 0, "green"), (0, 33, "blue"), (50, 33, "white")]:
        chart.paste(color, (x, y, x + 51, y + 34))
    checker = Image.fromarray((np.indices((67, 101)).sum(axis=0) % 2 * 255).astype("uint8")).convert("RGB")
    convert = augmentation.image_to_pillow

    def opaque(snapshot):
        assert (snapshot.toarray(colorType=skia.kRGBA_8888_ColorType)[:, :, 3] == 255).all()
        return convert(snapshot)

    monkeypatch.setattr(augmentation, "image_to_pillow", opaque)
    result = augmentation.resize_image(chart, size, "mipmap")
    assert result.mode == "RGB" and result.size == size
    assert result.tobytes() == augmentation.resize_image(chart, size, "mipmap").tobytes()
    for x in (0, -1):
        for y in (0, -1):
            assert result.getpixel((x, y)) == chart.getpixel((x, y))
    raster = augmentation.pillow_to_image(checker).withDefaultMipmaps()
    assert raster.hasMipmaps()
    surface = skia.Surface(*size)
    sampling = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
    surface.getCanvas().drawImageRect(raster, skia.Rect.MakeWH(*size), sampling)
    mip = augmentation.resize_image(checker, size, "mipmap")
    assert mip.tobytes() == convert(surface.makeImageSnapshot()).tobytes()
    linear = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kNone)
    surface.getCanvas().drawImageRect(raster, skia.Rect.MakeWH(*size), linear)
    assert np.asarray(mip).std() < np.asarray(convert(surface.makeImageSnapshot())).std()


def test_identity_and_missing_mipmaps(monkeypatch):
    from synthetic_scenes import augmentation
    from types import SimpleNamespace

    image = Image.new("RGB", (11, 7))
    monkeypatch.setattr(Image.Image, "resize", lambda *args, **kwargs: pytest.fail("unexpected resize"))
    monkeypatch.setattr(augmentation, "pillow_to_image", lambda image: pytest.fail("unexpected conversion"))
    for method in ("nearest", "bilinear", "bicubic", "lanczos", "mipmap"):
        assert augment_scene(image, {"boards": []}, resize_factor=1.01, resampling=method)[0] is image
    monkeypatch.setattr(augmentation, "pillow_to_image", lambda image: SimpleNamespace(withDefaultMipmaps=lambda: None))
    with pytest.raises(RuntimeError, match="mipmap"):
        augmentation.resize_image(image, (5, 3), "mipmap")
