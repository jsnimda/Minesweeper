"""Positive source geometry and inference-aligned observation contracts."""
from copy import deepcopy
import random

from PIL import Image
import numpy as np
import pytest

from grid_geometry.dataset.positive_preprocessing import captured_geometry, preprocess_positive
from grid_geometry.dataset.targets import known_mask_from_metadata, phase_targets


def _source(*, pitch=(20., 20.), gap=2., scale=(1., 1.), box=(50., 60., 208., 218.), size=(500, 500)):
    sx, sy = scale
    native = {'board_id': 'b', 'style_parameters': {'pitch_x': pitch[0], 'pitch_y': pitch[1], 'gap': gap}}
    board = {'board_id': 'b', 'boxes': {'grid': tuple(v * (sx if i % 2 == 0 else sy) for i, v in enumerate(box))}}
    annotations = {'boards': [board]}
    provenance = {'native_annotations': {'boards': [native]}, 'capture_transform': {'actual_scale': scale}}
    return Image.new('RGB', size), annotations, provenance


def test_capture_geometry_uses_native_pitch_and_gap_with_actual_axis_scales():
    _, annotations, provenance = _source(pitch=(20, 24), gap=4, scale=(.5, .75))
    geometry = captured_geometry(annotations, provenance)
    assert geometry.visible_box == pytest.approx((25, 45, 104, 163.5))
    assert (geometry.origin_x, geometry.origin_y, geometry.pitch_x, geometry.pitch_y) == pytest.approx((24, 43.5, 10, 18))
    assert annotations['boards'][0]['boxes']['grid'][2] / 8 != geometry.pitch_x


def test_small_board_crop_geometry_and_padding():
    image, annotations, provenance = _source(box=(15.25, 18.5, 113.25, 116.5), size=(200, 200))
    tile, geometry, meta = preprocess_positive(image, annotations, provenance, random.Random(1))
    assert tile.size == (384, 384)
    assert meta['requested_crop'] == (-5, -2, 134, 137)
    assert meta['nominal_scale'] == 1
    assert (geometry.origin_x, geometry.origin_y) == pytest.approx((19.25, 19.5))
    assert geometry.visible_box == pytest.approx((20.25, 20.5, 118.25, 118.5))
    assert meta['board_coverage_fraction'] == 1
    assert all(meta['visible_sides'].values())
    assert not any(meta['truncated_sides'].values())
    targets, phase_mask, occupancy_mask = phase_targets(tile.size, geometry,
        known_mask=known_mask_from_metadata(tile.size, meta), observed_box=meta["known_box"])
    assert not occupancy_mask.all() and targets[4, 0, 0] == 0
    assert not phase_mask[0, 0] and phase_mask[30, 30]
    assert not phase_mask[:2].any() and not phase_mask[:, :5].any()
    assert not targets[4, :2, :].any() and not targets[4, :, :5].any()
    assert np.all(targets[4, 139:, :] == 0) and np.all(targets[4, :, 139:] == 0)


def test_grid_adjacent_to_off_image_padding_uses_known_region():
    image, annotations, provenance = _source(box=(1, 20, 99, 118), size=(200, 200))
    tile, geometry, meta = preprocess_positive(image, annotations, provenance, random.Random(1))
    assert meta['known_box'][0] > 0
    assert 0 < meta['known_pixel_fraction'] < 1
    assert tile.size == (384, 384)


def test_power_of_two_scale_uses_actual_rounded_axis_scales():
    image, annotations, provenance = _source(pitch=(100, 120), gap=0,
        box=(60.2, 70.2, 560.2, 550.2), size=(800, 800))
    _, geometry, meta = preprocess_positive(image, annotations, provenance, random.Random(5))
    assert meta['nominal_scale'] == .5
    x0, y0, x1, y1 = meta['requested_crop']
    sx = round((x1-x0) * .5) / (x1-x0)
    sy = round((y1-y0) * .5) / (y1-y0)
    assert sx != sy
    assert meta['actual_scale'] == (sx, sy)
    assert (geometry.pitch_x, geometry.pitch_y) == pytest.approx((100*sx, 120*sy))
    tx, ty = meta['selected_tile_box'][:2]
    assert (geometry.origin_x, geometry.origin_y) == pytest.approx(((60.2-x0)*sx-tx, (70.2-y0)*sy-ty))
    assert geometry.visible_box == pytest.approx(((60.2-x0)*sx-tx, (70.2-y0)*sy-ty,
                                                   (560.2-x0)*sx-tx, (550.2-y0)*sy-ty))


@pytest.mark.parametrize('pitch', [(5, 20), (100, 5), (100, 10), (1100, 1100)])
def test_no_scale_supports_both_axes(pitch):
    image, annotations, provenance = _source(pitch=pitch, gap=0, box=(20, 20, 400, 400))
    with pytest.raises(ValueError, match='no inference scale'):
        preprocess_positive(image, annotations, provenance, random.Random(1))


def test_large_board_selects_one_eligible_tile_uniformly_and_deterministically():
    image, annotations, provenance = _source(box=(40, 40, 1240, 1240), size=(1300, 1300))
    class PickLast:
        def choice(self, values):
            self.count = len(values)
            return values[-1]
    rng = PickLast()
    _, geometry, meta = preprocess_positive(image, annotations, provenance, rng)
    assert rng.count == meta['eligible_tiles'] > 1
    assert meta['tile_layout'][0] > 1 and meta['tile_layout'][1] > 1
    assert meta['board_coverage_fraction'] < 1
    assert any(meta['truncated_sides'].values())
    assert min(meta['visible_periods']) >= 3
    assert geometry.visible_box[0] < 0
    first = preprocess_positive(image, annotations, provenance, random.Random(71))[2]
    second = preprocess_positive(image, annotations, provenance, random.Random(71))[2]
    assert first == second


def test_rejects_insufficient_or_unknown_board_evidence():
    image, annotations, provenance = _source(box=(20, 20, 60, 60), size=(100, 100))
    with pytest.raises(ValueError, match='no tile'):
        preprocess_positive(image, annotations, provenance, random.Random(1))
    image, annotations, provenance = _source(box=(300, 300, 400, 400), size=(100, 100))
    with pytest.raises(ValueError, match='outside the screenshot'):
        preprocess_positive(image, annotations, provenance, random.Random(1))


def test_board_identity_must_match():
    _, annotations, provenance = _source()
    provenance = deepcopy(provenance)
    provenance['native_annotations']['boards'][0]['board_id'] = 'other'
    with pytest.raises(ValueError, match='matching board'):
        captured_geometry(annotations, provenance)


def test_known_rectangle_preserves_conservative_resize_support():
    from grid_geometry.recognition.observation_planning import known_rectangle, prepare_observations

    plan = prepare_observations(Image.new("RGB", (40, 40)), (-10, -10, 50, 50),
                                scale=.5, tile_size=(32, 32))
    tile = plan.tiles[0]
    box = known_rectangle(tile.known_mask)
    assert box == (6, 6, 24, 24)
    assert not tile.known_mask[5].any() and tile.known_mask[6, 6]
