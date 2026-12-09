"""Source-coordinate consensus and occupancy fusion of initial and retry tiles."""
from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition import boundary_evidence
from grid_geometry.recognition.boundary_evidence import (
    estimate_boundary_lattice,
    fuse_boundary_occupancy,
)
from grid_geometry.recognition.boundary_search import (
    BoundarySearchObservation,
    BoundarySearchResult,
)
from grid_geometry.recognition.boundary_validation import measure_boundary_occupancy
from grid_geometry.recognition.decoder import AxisExtent, FrequencyCandidate, GridHypothesis
from grid_geometry.recognition.global_geometry import fuse_occupancy
from grid_geometry.recognition.observation_planning import known_rectangle, prepare_observations
from grid_geometry.recognition.tiles import TileObservation, consensus, periodic_distance


def _tile(image, box, *, scale=1.0, tile_size=(40, 40)):
    plan = prepare_observations(image, box, scale=scale, tile_size=tile_size, overlap=0)
    assert plan.layout == (1, 1)
    return plan.tiles[0]


def _fields(tile, occupancy=0.0):
    values = np.zeros((9, tile.image.height, tile.image.width), dtype=np.float32)
    values[4] = occupancy
    return values


def _search(*observations, initial_indices=(0,)):
    return BoundarySearchResult(tuple(observations), (), initial_indices, 0, 0, 0)


def test_lattice_uses_actual_scales_offsets_and_known_rectangle(monkeypatch):
    image = Image.new("RGB", (500, 400))
    first = _tile(image, (-10, 20, 151, 181), scale=0.5, tile_size=(80, 80))
    retry = _tile(image, (120, 20, 280, 180), scale=0.5, tile_size=(80, 80))
    empty = _tile(image, (-200, -200, -120, -120), tile_size=(80, 80))
    search = _search(
        BoundarySearchObservation(first, _fields(first)),
        BoundarySearchObservation(empty, None),
        BoundarySearchObservation(retry, _fields(retry)),
    )
    calls = []

    def local(tile, fields, **kwargs):
        calls.append(tile)
        x0, y0, x1, y1 = known_rectangle(tile.known_mask)
        ox, oy = tile.screen_to_input((3.0, 7.0)) - (x0, y0)
        px, py = tile.pitch_to_input((24.0, 24.0))
        h = GridHypothesis(
            AxisExtent(ox, px, 8, None, None, True, True),
            AxisExtent(oy, py, 8, None, None, True, True),
            FrequencyCandidate(px, ox % px, 1, 1),
            FrequencyCandidate(py, oy % py, 1, 1),
            1, 0, 1,
        )
        box = (tile.box[0] + x0, tile.box[1] + y0, tile.box[0] + x1, tile.box[1] + y1)
        return TileObservation(box, h, True)

    monkeypatch.setattr(boundary_evidence, "observation_from_prepared", local)
    result = estimate_boundary_lattice(search)
    assert calls[0] is first and calls[1] is retry and len(calls) == 2
    assert result.observations[0].hypothesis.x.pitch != result.observations[2].hypothesis.x.pitch
    assert result.lattice.inliers == (0, 2)
    assert result.lattice.rejected == (1,)
    assert not result.lattice.ambiguous
    assert result.lattice.pitch_x == pytest.approx(24)
    assert result.lattice.pitch_y == pytest.approx(24)
    assert periodic_distance(result.lattice.origin_x, 3, 24) == pytest.approx(0)
    assert periodic_distance(result.lattice.origin_y, 7, 24) == pytest.approx(0)


def test_actual_local_decoder_and_source_lattice():
    image = Image.new("RGB", (400, 400))
    tile = _tile(image, (80, 60, 368, 348), scale=0.5, tile_size=(144, 144))
    # Exact target in input coordinates; source origin is (128, 108),
    # source pitch is 24, not 12. No predictor is called by this module.
    fields = phase_targets((144, 144), PhaseGeometry(24, 24, 12, 12, (24, 24, 120, 120)))[0]
    result = estimate_boundary_lattice(_search(BoundarySearchObservation(tile, fields)))
    assert result.observations[0].local_valid
    assert result.lattice.pitch_x == pytest.approx(24, abs=0.1)
    assert result.lattice.pitch_y == pytest.approx(24, abs=0.1)
    assert periodic_distance(result.lattice.origin_x, 128, 24) < 0.5
    assert periodic_distance(result.lattice.origin_y, 108, 24) < 0.5


def test_consensus_retains_ambiguity_and_validates_transforms():
    extent = AxisExtent(0, 12, 8, None, None, True, True)
    evidence = FrequencyCandidate(12, 0, 1, 1)
    h = GridHypothesis(extent, extent, evidence, evidence, 1, 0, 1)
    a = TileObservation((0, 0, 96, 96), h, True)
    b = replace(a, hypothesis=replace(h, x=replace(extent, origin=5)))
    observations = [a, b]
    identity = [(0, 0, 1, 1)] * 2
    assert consensus(observations, source_transforms=identity) == consensus(observations)
    assert consensus(observations, source_transforms=identity).ambiguous
    with pytest.raises(ValueError, match="source transforms"):
        consensus(observations, source_transforms=[(0, 0, 1, 1)])
    with pytest.raises(ValueError, match="source transforms"):
        consensus(observations, source_transforms=[(0, 0, 0, 1)] * 2)


def test_aligned_overlap_matches_legacy_occupancy_fusion():
    image = Image.new("RGB", (60, 40))
    plan = prepare_observations(image, (0, 0, 60, 40), tile_size=(40, 40), overlap=0)
    assert plan.layout == (2, 1)
    fields = tuple(_fields(tile, value) for tile, value in zip(plan.tiles, (0.2, 0.8)))
    search = _search(
        *(BoundarySearchObservation(tile, values) for tile, values in zip(plan.tiles, fields)),
        initial_indices=(0, 1),
    )
    result = fuse_boundary_occupancy(search)
    legacy = [TileObservation(tile.box, None, False, fields=values) for tile, values in zip(plan.tiles, fields)]
    probabilities, weights = fuse_occupancy(legacy, (40, 60))
    assert result.source_box == (0, 0, 60, 40)
    np.testing.assert_allclose(result.occupancy, probabilities[0], atol=1e-7)
    np.testing.assert_allclose(result.weights, weights, atol=1e-12)


def test_zero_overlap_initial_seam_has_no_gap():
    image = Image.new("RGB", (80, 40))
    plan = prepare_observations(image, (0, 0, 80, 40), tile_size=(40, 40), overlap=0)
    result = fuse_boundary_occupancy(_search(
        *(BoundarySearchObservation(tile, _fields(tile, 1)) for tile in plan.tiles),
        initial_indices=(0, 1),
    ))
    assert result.source_box == (0, 0, 80, 40)
    assert np.all(result.weights > 0)
    assert np.all(result.occupancy == 1)


def test_unknown_padding_is_not_fused():
    image = Image.new("RGB", (80, 80))
    tile = _tile(image, (-8, -6, 32, 34))
    values = _fields(tile, 1)
    values[4, tile.known_mask] = 0.25
    result = fuse_boundary_occupancy(_search(BoundarySearchObservation(tile, values)))
    assert result.source_box == (0, 0, 32, 34)
    assert result.occupancy.shape == (34, 32)
    assert np.all(result.occupancy == 0.25)
    assert np.all(result.weights > 0)


def test_retry_resampling_uses_actual_anisotropic_scale_and_fractional_offset():
    image = Image.new("RGB", (200, 200))
    first = _tile(image, (20, 20, 100, 100), scale=0.5)
    retry = _tile(image, (81, 20, 160, 101), scale=0.5)
    assert retry.crop_transform.scale_x != retry.crop_transform.scale_y

    def linear_field(tile):
        x, y = np.meshgrid(np.arange(40) + 0.5, np.arange(40) + 0.5)
        source = tile.input_to_screen(np.stack((x, y), axis=-1))
        return _fields(tile, 0.1 + 0.002 * source[..., 0] + 0.001 * source[..., 1])

    result = fuse_boundary_occupancy(_search(
        BoundarySearchObservation(first, linear_field(first)),
        BoundarySearchObservation(retry, linear_field(retry)),
    ))
    assert result.source_box == (20, 20, 160, 102)
    assert result.occupancy.shape == (41, 70)
    for column in (20, 35, 50):
        # Interior reference centers in first-only, overlapping and retry-only areas.
        x, y = 20 + (column + 0.5) * 2, 61
        assert result.occupancy[20, column] == pytest.approx(0.1 + 0.002 * x + 0.001 * y, abs=1e-6)
    assert not result.weights[-1].any()
    assert np.isnan(result.occupancy[-1]).all()


def test_retry_can_extend_raster_left_and_above_initial_region():
    image = Image.new("RGB", (120, 120))
    first = _tile(image, (40, 40, 80, 80))
    left = _tile(image, (20, 40, 60, 80))
    top = _tile(image, (40, 20, 80, 60))
    result = fuse_boundary_occupancy(_search(*(
        BoundarySearchObservation(tile, _fields(tile, 1)) for tile in (first, left, top)
    )))
    assert result.source_box == (20, 20, 80, 80)
    assert not result.weights[:20, :20].any()
    assert np.isnan(result.occupancy[:20, :20]).all()
    measurements = measure_boundary_occupancy(
        result.occupancy, result.weights,
        source_box=result.source_box, rectangle_box=(20, 20, 80, 80),
    )
    assert measurements.coverage == pytest.approx(3200 / 3600)
    assert measurements.interior_confidence == pytest.approx(measurements.coverage)
    assert measurements.explained_fraction == 1


def test_missing_predictions_do_not_create_evidence():
    image = Image.new("RGB", (100, 100))
    tile = _tile(image, (0, 0, 40, 40))
    search = _search(BoundarySearchObservation(tile, None))
    assert fuse_boundary_occupancy(search) is None
    result = estimate_boundary_lattice(search)
    assert result.lattice is None
    assert not result.observations[0].local_valid
    assert fuse_boundary_occupancy(_search(initial_indices=())) is None
    assert estimate_boundary_lattice(_search(initial_indices=())).lattice is None
