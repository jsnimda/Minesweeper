"""Exercise every canonical class in the evaluation gallery palettes."""

from base64 import b64decode
from io import BytesIO
import re

import numpy as np
from PIL import Image
import pytest

from cell_recognition.evaluation_visualize import (
    CONTENT_COLORS, SURFACE_COLORS, VISIBLE_COLORS, _palette_grid,
)
from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES


@pytest.mark.parametrize('names,colors', [
    (VISIBLE_CLASSES, VISIBLE_COLORS),
    (CONTENT_CLASSES, CONTENT_COLORS),
    (SURFACE_CLASSES, SURFACE_COLORS),
])
def test_palette_grid_covers_all_canonical_classes(names, colors):
    values = np.arange(len(names)).reshape(1, -1)
    html = _palette_grid('All classes', values, np.ones_like(values, dtype=bool), names, colors)
    assert len(colors) == len(names)
    assert len(set(colors)) == len(names)
    for name, color in zip(names, colors, strict=True):
        assert f'background:{color}' in html
        assert f'{name}</span>' in html
    encoded = re.search(r'data:image/png;base64,([^" ]+)', html).group(1)
    image = Image.open(BytesIO(b64decode(encoded)))
    for index, color in enumerate(colors):
        assert image.getpixel((index * 8 + 4, 4)) == tuple(bytes.fromhex(color[1:]))


def test_palette_grid_rejects_incomplete_palette_even_if_missing_class_is_absent():
    with pytest.raises(ValueError, match='one color per class'):
        _palette_grid('Incomplete', np.array([[0]]), np.array([[True]]), ('a', 'b'), ('#000000',))
