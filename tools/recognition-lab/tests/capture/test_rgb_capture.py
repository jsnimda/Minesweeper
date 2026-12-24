from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from PIL import Image
from PySide6.QtGui import QImage

from recognition_lab.capture.frame import Frame
from recognition_lab.capture.screen import _mss_rgb, _qt_rgb
from recognition_lab.recognition.pipeline import _native_rgb_array, _rgb_image


def test_qt_padded_rows_match_previous_pillow_conversion():
    raw = bytearray([10, 20, 30, 40, 50, 60, 70, 80, 99, 99, 99, 99,
                     90, 100, 110, 120, 130, 140, 150, 160, 99, 99, 99, 99])
    qimage = QImage(raw, 2, 2, 12, QImage.Format.Format_RGBA8888)
    expected = np.array(Image.frombytes('RGBA', (2, 2), bytes(raw), 'raw', 'RGBA', 12).convert('RGB'))
    actual = _qt_rgb(qimage)
    raw[:] = bytes(len(raw))
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.owndata and actual.flags.c_contiguous


def test_mss_matches_previous_rgb_and_owns_pixels():
    from mss.screenshot import ScreenShot
    raw = bytearray([3, 2, 1, 255, 6, 5, 4, 255, 9, 8, 7, 255, 12, 11, 10, 255])
    shot = ScreenShot(raw, {'left': 0, 'top': 0, 'width': 2, 'height': 2})
    expected = np.array(Image.frombytes('RGB', shot.size, shot.rgb))
    actual = _mss_rgb(shot)
    raw[:] = bytes(len(raw))
    np.testing.assert_array_equal(actual, expected)
    assert actual.flags.owndata and actual.flags.c_contiguous


def test_frame_and_cell_array_identity():
    pixels = np.arange(36, dtype=np.uint8).reshape(3, 4, 3).copy()
    frame = Frame(pixels, None, '')
    assert not frame.image.flags.writeable
    assert frame.image is pixels and frame.size == (4, 3)
    assert _native_rgb_array(frame.image) is pixels
    np.testing.assert_array_equal(np.asarray(_rgb_image(pixels)), pixels)
    with pytest.raises(ValueError):
        Frame(pixels[:, ::2], None, '')
    with pytest.raises(FrozenInstanceError):
        frame.image = Image.new('RGB', (4, 3))
    assert frame.image is pixels
