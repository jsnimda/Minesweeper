"""Preparation contracts; these tests require no model or display."""
import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.global_geometry import fuse_occupancy
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.tile_layout import adaptive_tile_starts, tile_starts
from grid_geometry.recognition.tiles import TileObservation
from grid_geometry.preprocessing import preprocess_image


@pytest.mark.parametrize('length, expected', [(200, [0]), (384, [0]), (400, [0, 16]),
                                             (1000, [0, 205, 411, 616])])
def test_adaptive_starts(length, expected):
    assert adaptive_tile_starts(length, 384, 96) == expected


@pytest.mark.parametrize('length,tile,overlap', [(384, 384, 0), (400, 384, 96),
                                                  (2001, 384, 127), (600, 200, 50)])
def test_spacing_guarantees(length, tile, overlap):
    positions = adaptive_tile_starts(length, tile, overlap)
    assert positions[0] == 0
    assert positions[-1] == max(0, length-tile)
    strides = np.diff(positions)
    if len(strides):
        assert max(strides)-min(strides) <= 1
        assert max(strides) <= tile-overlap
        assert len(strides) == (length-tile + tile-overlap-1)//(tile-overlap)


@pytest.mark.parametrize('args', [(0, 384, 0), (10, 0, 0), (10, 4, -1),
                                  (10, 4, 4), (1.5, 4, 0), (True, 4, 0)])
def test_invalid_planner(args):
    with pytest.raises(ValueError):
        adaptive_tile_starts(*args)


def test_layout_and_baselines():
    image = Image.new('RGB', (800, 600))
    plan = prepare_observations(image, (0, 0, 400, 400), overlap=96)
    assert plan.layout == (2, 2)
    assert [t.box for t in plan.tiles] == [(0, 0, 384, 384), (16, 0, 400, 384),
                                          (0, 16, 384, 400), (16, 16, 400, 400)]
    assert prepare_observations(image, (0, 0, 800, 200), overlap=96).layout == (3, 1)
    assert tile_starts(1000, 384, 96) == [0, 288, 576, 616]
    canvas, transform = preprocess_image(Image.new('RGB', (400, 200)))
    assert canvas.size == (384, 384) and transform.offset == (0, 96)


@pytest.mark.parametrize('box,known_box', [((-3, 0, 10, 10), (3, 0, 13, 10)),
    ((0, -3, 10, 10), (0, 3, 10, 13)), ((0, 0, 13, 10), (0, 0, 10, 10)),
    ((0, 0, 10, 13), (0, 0, 10, 10)), ((-3, -2, 13, 12), (3, 2, 13, 12))])
def test_offscreen_and_model_padding(box, known_box):
    image = Image.new('RGB', (10, 10), (0, 0, 0))
    tile = prepare_observations(image, box, tile_size=(32, 32)).tiles[0]
    x0, y0, x1, y1 = known_box
    expected = np.zeros((32, 32), dtype=bool)
    expected[y0:y1, x0:x1] = True
    assert np.array_equal(tile.known_mask, expected)
    assert np.all(np.asarray(tile.image) == 0)  # black alone cannot indicate coverage


@pytest.mark.parametrize('scale', [1., .5, .25, .125])
def test_scaling_and_round_trip(scale):
    image = Image.new('RGB', (407, 205), 'white')
    plan = prepare_observations(image, (-3, -5, 404, 200), scale=scale, overlap=16)
    assert plan.transform.resized_size == (max(1, round(407*scale)), max(1, round(205*scale)))
    tile = plan.tiles[-1]
    coords = np.array([[4.25, 10.75], [101.5, 30.125]])
    np.testing.assert_allclose(tile.input_to_screen(tile.screen_to_input(coords)), coords)
    box = np.array([4.25, 10.75, 101.5, 30.125])
    np.testing.assert_allclose(tile.input_to_screen(tile.screen_to_input(box)), box)
    np.testing.assert_allclose(tile.pitch_to_screen(tile.pitch_to_input((13.25, 7.5))), (13.25, 7.5))
    if scale < 1:
        assert not tile.known_mask[0, 0]


def test_unknown_not_fused_and_cannot_vote():
    plan = prepare_observations(Image.new('RGB', (10, 10)), (-2, 0, 10, 10), tile_size=(16, 16))
    tile = plan.tiles[0]
    fields = np.ones((9, 10, 12), dtype=float)
    observation = TileObservation(tile.box, None, False, fields=fields, known_mask=tile.tile_known_mask)
    occupancy, weights, diagnostics = fuse_occupancy([observation], (10, 12), retain_diagnostics=True)
    assert np.isnan(occupancy[:, :, :2]).all() and not weights[:, :2].any()
    assert (occupancy[:, :, 2:] == 1).all()
    assert not diagnostics['observation_count'][:, :2].any()
    with pytest.raises(ValueError, match='fully observed'):
        TileObservation(tile.box, None, True, fields=fields, known_mask=tile.tile_known_mask)


@pytest.mark.parametrize('scale', [0, -1, 1.01, float('nan'), True])
def test_invalid_scale(scale):
    with pytest.raises(ValueError):
        prepare_observations(Image.new('RGB', (10, 10)), (0, 0, 10, 10), scale=scale)


def test_resize_marks_filter_boundary_unknown():
    image = Image.new('RGB', (80, 40), 'white')
    tile = prepare_observations(image, (-8, 0, 72, 40), scale=.5,
                                tile_size=(64, 32)).tiles[0]
    # The bilinear filter reaches across the screenshot boundary near x=4.
    assert not tile.known_mask[5, 3]
    assert not tile.known_mask[5, 4]
    assert tile.known_mask[5, 5]
    assert not tile.known_mask[20:, :].any()


def test_fully_offscreen_and_invalid_crop():
    image = Image.new('RGB', (10, 10))
    tile = prepare_observations(image, (20, 20, 30, 30), tile_size=(16, 16)).tiles[0]
    assert not tile.known_mask.any()
    for box in [(0, 0, 0, 10), (0, 0, 1.5, 10), (0, 0, 10)]:
        with pytest.raises(ValueError):
            prepare_observations(image, box)


def test_known_rectangle_handoff_and_coverage(monkeypatch):
    from types import SimpleNamespace
    from grid_geometry.recognition import tiles
    from grid_geometry.recognition.observation_planning import observation_from_prepared
    from grid_geometry.recognition.decoder import AxisExtent, FrequencyCandidate, GridHypothesis
    from grid_geometry.dataset.targets import PhaseGeometry, phase_targets

    plan = prepare_observations(Image.new('RGB', (96, 96)), (-7, -9, 110, 110), tile_size=(128, 128))
    tile = plan.tiles[0]
    fields = np.zeros((9, 128, 128), dtype=np.float32)
    fields[:, 9:105, 7:103] = phase_targets((96, 96), PhaseGeometry(-12, -12, 12, 12, (-12, -12, 108, 108)))[0]
    axis = AxisExtent(-12, 12, 10, None, None, True, True)
    evidence = FrequencyCandidate(12, 0, 1, 1)
    hypothesis = GridHypothesis(axis, axis, evidence, evidence, 1, 0, 1)
    monkeypatch.setattr(tiles, 'decode_phase', lambda f: SimpleNamespace(hypotheses=[hypothesis], status='fitted', reasons=()))
    observation = observation_from_prepared(tile, fields)
    assert observation.box == (7, 9, 103, 105)
    assert observation.known_box == (7, 9, 103, 105)
    assert observation.local_valid
    assert observation.hypothesis.x.start_censored and observation.hypothesis.x.end_censored
    assert observation.full_fields is fields and observation.input_array.shape == (128, 128, 3)
    np.testing.assert_allclose(tile.input_to_screen(observation.known_box), (0, 0, 96, 96))
    occupancy, weights = fuse_occupancy([observation], (119, 117))
    assert np.isnan(occupancy[:, :9]).all() and not weights[:, :7].any()
    assert (weights[9:105, 7:103] > 0).all()


def test_handoff_empty_small_and_downsampled():
    from grid_geometry.recognition.observation_planning import observation_from_prepared, known_rectangle
    image = Image.new('RGB', (10, 10))
    tile = prepare_observations(image, (20, 20, 30, 30), tile_size=(16, 16)).tiles[0]
    empty = observation_from_prepared(tile, np.zeros((9, 16, 16)))
    assert empty.fields is None and not empty.local_valid and empty.full_fields is not None
    assert not fuse_occupancy([empty], (10, 10))[1].any()
    tile = prepare_observations(image, (9, 0, 12, 5), tile_size=(16, 16)).tiles[0]
    tiny = observation_from_prepared(tile, np.zeros((9, 16, 16)))
    assert tiny.box == (0, 0, 1, 5) and not tiny.local_valid and tiny.decoding is None
    tile = prepare_observations(Image.new('RGB', (80, 40)), (-8, 0, 72, 40), scale=.5, tile_size=(64, 32)).tiles[0]
    assert known_rectangle(tile.known_mask) == (5, 0, 40, 20)
    with pytest.raises(ValueError):
        known_rectangle(np.array([[True, False], [False, True]]))
