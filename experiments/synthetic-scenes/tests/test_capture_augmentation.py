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
