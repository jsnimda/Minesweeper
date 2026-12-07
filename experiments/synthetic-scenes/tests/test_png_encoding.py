from io import BytesIO
import sys

import numpy as np
from PIL import Image
import pytest

from synthetic_scenes.png_encoding import encode_png, export_png


@pytest.mark.parametrize('size,pattern', [((1, 1), 'solid'), ((3, 5), 'solid'), ((17, 11), 'pattern')])
def test_encoders_preserve_rgb(tmp_path, size, pattern):
    pytest.importorskip('fpng')
    pixels = np.empty((size[1], size[0], 3), dtype=np.uint8)
    if pattern == 'solid':
        pixels[:] = (17, 128, 251)
    else:
        y, x = np.indices(pixels.shape[:2])
        pixels[:] = np.stack(((x * 71 + y * 13) % 256, (x + y) % 2 * 255, (x * 19 + y * 97) % 256), axis=-1)
    image = Image.fromarray(pixels)
    decoded = []
    for encoder, compression in [('pillow', 1), ('fpng', None)]:
        data = encode_png(image, encoder=encoder, compression=compression)
        path = tmp_path / f'{encoder}.png'
        export_png(image, path, encoder=encoder, compression=compression)
        for source in (BytesIO(data), path):
            with Image.open(source) as result:
                decoded.append(np.asarray(result).copy())
    assert all(np.array_equal(item, pixels) for item in decoded)


def test_invalid_options_and_missing_dependency(monkeypatch):
    image = Image.new('RGB', (2, 2))
    with pytest.raises(ValueError, match='encoder'):
        encode_png(image, encoder='other')
    for compression in (-1, 10, True, None):
        with pytest.raises(ValueError, match='compression'):
            encode_png(image, compression=compression)
    with pytest.raises(ValueError, match='Pillow'):
        encode_png(image, encoder='fpng', compression=1)
    monkeypatch.setitem(sys.modules, 'fpng', None)
    with pytest.raises(ImportError, match='fpng'):
        encode_png(image, encoder='fpng')


def test_pillow_compression_is_forwarded(monkeypatch, tmp_path):
    image = Image.new('RGB', (4, 4))
    original = image.save
    levels = []
    def save(*args, **kwargs):
        levels.append(kwargs['compress_level'])
        return original(*args, **kwargs)
    monkeypatch.setattr(image, 'save', save)
    encode_png(image, compression=0)
    export_png(image, tmp_path / 'image.png', compression=9)
    assert levels == [0, 9]
