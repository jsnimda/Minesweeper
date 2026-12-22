from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.observation_planning import PreparedTile, prepare_observations
from recognition_lab.history.dense_presentation import RecordedDenseEvidence
from recognition_lab.history.result_snapshots import DenseInspectionSnapshot
from recognition_lab.inspection.dense_inspection import CHANNEL_NAMES


def snapshot_for(tile, kind):
    fields = np.zeros((len(CHANNEL_NAMES), *tile.known_mask.shape), dtype=np.float32)
    transform = tile.crop_transform
    return DenseInspectionSnapshot(
        kind, 0, 0, CHANNEL_NAMES, fields.shape, fields.dtype.str, fields.tobytes(),
        tile.known_mask.tobytes(), tile.box, tile.requested_box, transform.source_size,
        transform.resized_size, transform.canvas_size, transform.offset, 1, 'cpu', 1.,
    )


@pytest.mark.parametrize('kind,mode,box,scale,canvas,resized', [
    ('trial', 'RGB', (2, 3, 13, 12), 1., (16, 16), (11, 9)),
    ('trial', 'L', (-3, -2, 18, 13), .5, (16, 16), (10, 8)),
    ('observation', 'RGBA', (-5, 2, 42, 23), .5, (8, 8), (24, 10)),
    ('observation', 'RGB', (35, 23, 58, 36), 1., (16, 16), (23, 13)),
])
def test_reconstructs_live_pixels(kind, mode, box, scale, canvas, resized):
    pixels = np.random.default_rng(29).integers(0, 256, (29, 43, 3), dtype=np.uint8)
    source = Image.fromarray(pixels).convert(mode)
    plan = prepare_observations(source, box, scale=scale, tile_size=canvas, overlap=2)
    assert plan.transform.resized_size == resized
    expected_crop = source.convert('RGB').crop(box).resize(resized, Image.Resampling.BILINEAR)
    if resized[0] > canvas[0]:
        assert plan.tiles[-1].box[0] > 0
    for tile in plan.tiles:
        recorded = RecordedDenseEvidence.decode(snapshot_for(tile, kind), source.convert('RGB'))
        assert isinstance(recorded.tile, PreparedTile)
        assert recorded.tile.image.size == tile.image.size == canvas
        assert recorded.tile.image.mode == tile.image.mode == 'RGB'
        np.testing.assert_array_equal(recorded.model_input, tile.image)
        expected = np.zeros((*canvas[::-1], 3), dtype=np.uint8)
        x0, y0, x1, y1 = tile.box
        expected[:y1-y0, :x1-x0] = np.asarray(expected_crop)[y0:y1, x0:x1]
        np.testing.assert_array_equal(tile.image, expected)
        np.testing.assert_array_equal(recorded.tile.known_mask, tile.known_mask)
        assert recorded.tile.known_mask is recorded.known_mask
        assert not recorded.known_mask.flags.writeable


@pytest.mark.parametrize('changes', [
    {}, {'requested_box': (0., 0, 10, 10)}, {'source_size': (11, 10)},
    {'offset': (1, 0), 'canvas_size': (11, 10)}, {'tile_box': (0, 0, 9, 10)},
])
def test_rgb_unavailable_preserves_arrays(changes):
    source = Image.new('RGB', (10, 10))
    tile, = prepare_observations(source, (0, 0, 10, 10), tile_size=(16, 16)).tiles
    snapshot = replace(snapshot_for(tile, 'trial'), **changes)
    recorded = RecordedDenseEvidence.decode(snapshot, source if changes else None)
    assert recorded.model_input is None
    np.testing.assert_array_equal(recorded.fields, snapshot.fields())
    np.testing.assert_array_equal(recorded.known_mask, tile.known_mask)
