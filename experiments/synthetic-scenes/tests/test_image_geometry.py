import pytest
from PIL import Image

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.image_geometry import capture_scale, capture_size, within_image_budget
from synthetic_scenes.sampling.effective_cell_size import meets_minimum_effective_cell_size


def test_capture_rounding_and_scales():
    assert capture_size((101, 103), .5) == (50, 52)
    assert capture_size((1, 2), .1) == (1, 1)
    assert capture_scale((101, 103), (50, 52)) == (50 / 101, 52 / 103)


@pytest.mark.parametrize('size, expected', [((10, 10), True), ((11, 1), False),
    ((10, 9), True), ((10, 10), True), ((0, 1), False), ((True, 1), False), ((10, 9, 1), False)])
def test_budget_dimension_boundary(size, expected):
    assert within_image_budget(size, {'max_dimension': 10, 'max_pixels': 100}) is expected


def test_budget_area_boundary():
    budget = {'max_dimension': 20, 'max_pixels': 100}
    assert within_image_budget((10, 10), budget)
    assert not within_image_budget((11, 10), budget)


def test_preflight_uses_augmentation_actual_scales():
    native = (101, 103)
    _, meta = augment_scene(Image.new('RGB', native), {'boards': []}, resize_factor=.5)
    scales = meta['augmentations'][-1]['actual_scale']
    request = {'mode': 'desktop', 'screen': {'width': native[0], 'height': native[1], 'scale': 1},
               'windows': [{'type': 'minesweeper', 'content': {'appearance': {'cell_size': 16, 'zoom': 1}}}]}
    plan = {0: {'cell_size': 16}}
    threshold = 16 * min(scales)
    assert meets_minimum_effective_cell_size(request, threshold, window_plan=plan, resize_factor=.5)
    assert not meets_minimum_effective_cell_size(request, threshold + 1e-6, window_plan=plan, resize_factor=.5)
