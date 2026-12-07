"""Image wallpaper geometry, decoding and adaptive sampling contracts."""
import random

import numpy as np
from PIL import Image
import pytest
import skia

from synthetic_scenes import render
from synthetic_scenes.image_conversion import image_to_pillow


class ImageProxy:
    def __init__(self, original, open_image):
        self.original = original
        self.open = open_image

    def __getattr__(self, name):
        return getattr(self.original, name)


def wallpaper(tmp_path, source_size, size, placement, **options):
    path = tmp_path / 'source.png'
    Image.new('RGB', source_size, (213, 37, 19)).save(path)
    spec = {'category': 'custom', 'seed': 12, 'placement': placement, **options}
    image, info = render._wallpaper(size, spec, {'custom': [path]})
    return image, info, path


@pytest.mark.parametrize(('source', 'size', 'placement', 'options', 'expected'), [
    ((12, 6), (8, 8), 'cover', {}, {'size': (8, 8)}),
    ((6, 12), (8, 8), 'cover', {}, {'size': (8, 8)}),
    ((7, 3), (10, 10), 'fit', {'background_color': '#123456'},
     {'size': (10, 4), 'position': (0, 3), 'background_color': '#123456'}),
    ((3, 7), (10, 10), 'fit', {},
     {'size': (4, 10), 'position': (3, 0), 'background_color': '#202020'}),
    ((8, 4), (13, 9), 'repeat', {'tile_size': (5, 5)}, {'tile_size': (5, 2)}),
    ((8, 4), (13, 9), 'repeat', {}, {'tile_size': (4, 2)}),
])
def test_geometry_and_metadata(tmp_path, source, size, placement, options, expected):
    image, info, path = wallpaper(tmp_path, source, size, placement, **options)
    assert (image.width(), image.height()) == size
    assert info == {'category': 'custom', 'seed': 12, 'asset': str(path),
                    'placement': placement, **expected}
    pixels = image.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType,
                           alphaType=skia.AlphaType.kUnpremul_AlphaType)
    assert np.all(pixels[:, :, 3] == 255)
    if placement == 'fit':
        assert tuple(pixels[0, 0, :3]) == ((18, 52, 86) if options else (32, 32, 32))
    if placement == 'repeat':
        assert tuple(pixels[-1, -1, :3]) == (213, 37, 19)


@pytest.mark.parametrize(('target', 'mipmapped'), [((20, 20), False), ((10, 10), False),
                                                    ((5, 5), False), ((4, 4), True)])
def test_sampling_threshold(tmp_path, monkeypatch, target, mipmapped):
    calls = []
    original = render.skia.SamplingOptions
    def sampling(*args):
        calls.append(args)
        return original(*args)
    monkeypatch.setattr(render.skia, 'SamplingOptions', sampling)
    wallpaper(tmp_path, (10, 10), target, 'fit')
    if target == (10, 10):
        assert calls == []
    else:
        assert len(calls[0]) == (2 if mipmapped else 1)


def test_fractional_cover_crop(tmp_path):
    path = tmp_path / 'stripes.png'
    pixels = np.zeros((4, 7, 3), dtype=np.uint8)
    pixels[:, :, 0] = np.arange(7) * 30
    Image.fromarray(pixels).save(path)
    image, _ = render._wallpaper((4, 4), {'category': 'custom', 'seed': 1}, {'custom': [path]})
    row = np.asarray(image_to_pillow(image))[2, :, 0]
    assert np.all(np.diff(row.astype(int)) > 0)
    assert abs(int(row[0]) + int(row[-1]) - 180) <= 3


def test_decoding_fallback_preserves_rgb_semantics(tmp_path, monkeypatch):
    path = tmp_path / 'alpha.png'
    Image.new('RGBA', (4, 4), (120, 40, 20, 0)).save(path)
    def fail_native(*args):
        raise AssertionError('special images must use Pillow')
    monkeypatch.setattr(render.skia, 'Image', ImageProxy(render.skia.Image, fail_native))
    assert image_to_pillow(render._wallpaper_source(path)).getpixel((0, 0)) == (120, 40, 20)


def test_native_decoding_and_failed_native_fallback(tmp_path, monkeypatch):
    path = tmp_path / 'rgb.png'
    Image.new('RGB', (4, 4), (20, 40, 60)).save(path)
    original = render.skia.Image.open
    calls = []
    def native(*args):
        calls.append(args)
        return original(*args)
    image_type = render.skia.Image
    monkeypatch.setattr(render.skia, 'Image', ImageProxy(image_type, native))
    assert image_to_pillow(render._wallpaper_source(path)).getpixel((0, 0)) == (20, 40, 60)
    assert calls
    monkeypatch.setattr(render.skia, 'Image', ImageProxy(image_type, lambda *args: None))
    assert image_to_pillow(render._wallpaper_source(path)).getpixel((0, 0)) == (20, 40, 60)


def test_seeded_asset_selection(tmp_path):
    paths = []
    for i in range(4):
        path = tmp_path / f'{i}.png'
        Image.new('RGB', (4, 4), (i, 0, 0)).save(path)
        paths.append(path)
    for seed in (0, 1, 123, 999):
        _, info = render._wallpaper((4, 4), {'category': 'custom', 'seed': seed}, {'custom': paths})
        assert info['asset'] == str(random.Random(seed).choice(paths))


def test_strong_downsampling_antialiases_checkerboard(tmp_path):
    path = tmp_path / 'checker.png'
    grid = (np.indices((128, 128)).sum(axis=0) % 2 * 255).astype(np.uint8)
    Image.fromarray(np.repeat(grid[:, :, None], 3, axis=2)).save(path)
    image, _ = render._wallpaper((13, 13), {'category': 'custom', 'seed': 1}, {'custom': [path]})
    pixels = np.asarray(image_to_pillow(image))
    assert np.max(np.abs(pixels.astype(int) - 128)) <= 10


@pytest.mark.parametrize('metadata', ['icc', 'orientation', 'palette'])
def test_special_metadata_uses_pillow(tmp_path, monkeypatch, metadata):
    path = tmp_path / 'special.png'
    image = Image.new('P' if metadata == 'palette' else 'RGB', (4, 4))
    options = {}
    if metadata == 'icc':
        options['icc_profile'] = b'example profile'
    if metadata == 'orientation':
        exif = Image.Exif()
        exif[274] = 6
        options['exif'] = exif
    image.save(path, **options)
    def fail_native(*args):
        raise AssertionError('special images must use Pillow')
    monkeypatch.setattr(render.skia, 'Image', ImageProxy(render.skia.Image, fail_native))
    result = render._wallpaper_source(path)
    assert (result.width(), result.height()) == (4, 4)


def test_missing_mipmaps_uses_pillow(tmp_path, monkeypatch):
    path = tmp_path / 'source.png'
    Image.new('RGB', (20, 20), (100, 120, 140)).save(path)
    original = render._wallpaper_source
    class WithoutMipmaps:
        def __init__(self, image):
            self.image = image
        def width(self):
            return self.image.width()
        def height(self):
            return self.image.height()
    monkeypatch.setattr(render, '_wallpaper_source', lambda path: WithoutMipmaps(original(path)))
    image, _ = render._wallpaper((4, 4), {'category': 'custom', 'seed': 1}, {'custom': [path]})
    assert image_to_pillow(image).getpixel((2, 2)) == (100, 120, 140)
