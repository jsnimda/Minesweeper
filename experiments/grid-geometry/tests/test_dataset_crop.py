import pytest

from grid_geometry.dataset.crop import crop_bounds


def test_crop_bounds_preserve_pixel_center_coordinates():
    metadata = {
        "known_box": [1.2, 2.2, 98.8, 99.8],
        "crop_box": [10, 20, 90, 80],
    }
    assert crop_bounds(metadata, (100, 100), 4) == (6, 16, 94, 84)
    assert crop_bounds(metadata, (100, 100), 100) == (1, 2, 99, 100)


def test_crop_bounds_reject_invalid_regions():
    with pytest.raises(ValueError, match="padding"):
        crop_bounds({}, (100, 100), -1)
    with pytest.raises(ValueError, match="known_box"):
        crop_bounds({"known_box": (0, 0, 101, 100)}, (100, 100), 0)
    with pytest.raises(ValueError, match="empty or too small"):
        crop_bounds({"crop_box": (10, 10, 11, 11)}, (100, 100), 0)
