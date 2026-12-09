"""Evidence extraction on controlled fields and exact fractional targets."""
import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition.global_geometry import RectangularSettings
from grid_geometry.recognition.joint_boundary import extract_evidence
from grid_geometry.recognition.rectangular_occupancy import integrate_cells


def extract(occupancy, boundaries=None, known=None, **options):
    height, width = occupancy.shape
    if boundaries is None:
        boundaries = np.zeros((4, height, width))
    if known is None:
        known = np.ones((height, width), dtype=bool)
    settings = {
        "pitch_x": 8.0,
        "pitch_y": 8.0,
        "origin_x": 0.0,
        "origin_y": 0.0,
        "domain": (0.0, 0.0, float(width), float(height)),
    }
    settings.update(options)
    return extract_evidence(occupancy, boundaries, known, **settings)


def test_directional_transitions_and_rectangle_totals():
    occupancy = np.zeros((32, 32))
    occupancy[8:24, 8:24] = 1
    evidence = extract(occupancy)
    for side, line, segment in (("left", 1, 1), ("right", 3, 1),
                                ("top", 1, 1), ("bottom", 3, 1)):
        strip = evidence.transitions[side]
        assert strip.transition[line, segment] == pytest.approx(1)
        assert strip.interior_mean[line, segment] == pytest.approx(1)
        assert strip.exterior_mean[line, segment] == pytest.approx(0)
        assert strip.interior_coverage[line, segment] == pytest.approx(1)
    assert evidence.transitions["right"].transition[1, 1] == pytest.approx(-1)
    assert evidence.rectangle_totals(1, 1, 3, 3) == pytest.approx((256, 256, 4))


def test_fractional_oracle_matches_cell_integrator_and_physical_offset():
    geometry = PhaseGeometry(7.25, -1.5, 8.5, 9.25, (8.1, 7.75, 24.1, 26.25))
    targets, _, known = phase_targets((40, 40), geometry)
    options = {
        "pitch_x": geometry.pitch_x,
        "pitch_y": geometry.pitch_y,
        "origin_x": geometry.origin_x,
        "origin_y": geometry.origin_y,
        "domain": (1.25, 2.0, 35.5, 38.0),
    }
    evidence = extract(targets[4], targets[5:], known, **options)
    reference = integrate_cells(targets[4], known, **options)
    assert (evidence.cells.x_start, evidence.cells.y_start) == (-1, 0)
    np.testing.assert_allclose(evidence.cells.integrated_occupancy, reference.integrated_occupancy)
    np.testing.assert_allclose(evidence.cells.coverage, reference.coverage)
    assert np.any((targets[4] > 0) & (targets[4] < 1))
    interval = evidence.boundary_interval("left", 0, 1, 3)
    assert interval.lattice_coordinate == pytest.approx(7.25)
    assert interval.positions[np.nanargmax(interval.mean)] == pytest.approx(8.5)
    assert interval.residual_cells[np.nanargmax(interval.mean)] != 0


def test_unknown_is_not_empty_and_invalid_uncovered_values_are_ignored():
    occupancy = np.zeros((24, 24))
    occupancy[:, 8:16] = 1
    known = np.ones((24, 24), dtype=bool)
    known[:, :8] = False
    occupancy[~known] = np.nan
    boundary = np.zeros((4, 24, 24))
    boundary[:, ~known] = np.inf
    evidence = extract(occupancy, boundary, known)
    strip = evidence.transitions["left"]
    assert np.isnan(strip.exterior_mean[1, 1])
    assert np.isnan(strip.transition[1, 1])
    assert strip.exterior_coverage[1, 1] == 0
    assert evidence.cells.signed_evidence[1, 0] == 0
    empty = extract(np.zeros((24, 24)))
    assert empty.cells.signed_evidence[1, 0] == pytest.approx(-1)
    occupancy[8, 8] = np.nan
    with pytest.raises(ValueError, match="occupancy"):
        extract(occupancy, boundary, known)
    occupancy[8, 8] = 0
    boundary[0, 8, 8] = 1.1
    with pytest.raises(ValueError, match="boundaries"):
        extract(occupancy, boundary, known)


def test_boundary_channels_are_independent_of_occupancy_and_interval():
    occupancy = np.zeros((32, 32))
    boundary = np.zeros((4, 32, 32))
    boundary[0, 8:16, 8] = 1
    boundary[0, 16:24, 9] = 1
    boundary[1, 8:24, 8] = .4
    evidence = extract(occupancy, boundary)
    first = evidence.boundary_interval("left", 1, 1, 2)
    second = evidence.boundary_interval("left", 1, 2, 3)
    combined = evidence.boundary_interval("left", 1, 1, 3)
    assert first.positions[np.nanargmax(first.mean)] == 8.5
    assert second.positions[np.nanargmax(second.mean)] == 9.5
    assert combined.mean.max() == pytest.approx(.5)
    assert combined.response.max() < first.response.max() + second.response.max()
    assert evidence.boundary_interval("right", 1, 1, 3).mean.max() == pytest.approx(.4)
    assert evidence.boundary_interval("top", 1, 1, 3).mean.max() == 0
    assert evidence.transitions["left"].transition[1, 1] == 0


def test_strong_transition_with_zero_boundary_and_negative_observation():
    values = np.zeros((32, 32))
    values[:, 8:24] = 1
    evidence = extract(values)
    assert evidence.transitions["left"].transition[1, 1] == pytest.approx(1)
    assert evidence.boundary_interval("left", 1, 1, 2).mean.max() == 0
    negative = extract(np.zeros((32, 32)))
    assert (negative.cells.signed_evidence < 0).all()
    assert negative.boundary_interval("bottom", 1, 1, 2).mean.max() == 0


def test_unobserved_interval_and_work_limits():
    known = np.zeros((32, 32), dtype=bool)
    evidence = extract(np.full((32, 32), np.nan), known=known)
    result = evidence.boundary_interval("left", 1, 1, 3)
    assert not result.observed.any()
    assert np.isnan(result.mean).all()
    with pytest.raises(ValueError, match="work limit"):
        extract(np.zeros((32, 32)), rectangular_settings=RectangularSettings(max_cells=2))
    with pytest.raises(ValueError, match="work limit"):
        extract(np.zeros((32, 32)), rectangular_settings=RectangularSettings(max_search_work=2))


def test_repeated_extraction_and_invalid_intervals():
    first = extract(np.full((32, 32), .4), origin_x=-.75, origin_y=1.25)
    second = extract(np.full((32, 32), .4), origin_x=-.75, origin_y=1.25)
    assert first.cells.x_start == second.cells.x_start
    assert first.cells.y_start == second.cells.y_start
    np.testing.assert_array_equal(first.cells.x_edges, second.cells.x_edges)
    np.testing.assert_array_equal(first.transitions["left"].transition, second.transitions["left"].transition)
    with pytest.raises(ValueError):
        first.boundary_interval("left", first.cells.x_start - 1, first.cells.y_start, first.cells.y_start + 1)


def test_subpixel_sampling_uses_one_coordinate_and_requires_both_pixels_known():
    boundary = np.zeros((4, 32, 32))
    boundary[0, :, 8] = 1
    boundary[0, :, 9] = .5
    known = np.ones((32, 32), dtype=bool)
    known[12, 9] = False
    boundary[:, 12, 9] = np.nan
    evidence = extract(np.zeros((32, 32)), boundary, known)
    result = evidence.boundary_interval("left", 1, 1, 2, physical_coordinate=8.75)
    assert result.positions.tolist() == [8.75]
    assert result.mean[0] == pytest.approx(.875)
    assert result.observed[0] == result.expected - 1
    with pytest.raises(ValueError, match="search band"):
        evidence.boundary_interval("left", 1, 1, 2, physical_coordinate=15)


def test_all_directional_channels_and_boundary_far_from_occupied_region():
    occupancy = np.zeros((40, 40))
    occupancy[24:32, 24:32] = 1
    boundary = np.zeros((4, 40, 40))
    boundary[0, 9:15, 8] = .2
    boundary[1, 9:15, 8] = .4
    boundary[2, 8, 9:15] = .6
    boundary[3, 8, 9:15] = .8
    evidence = extract(occupancy, boundary)
    for side, expected in (("left", .2), ("right", .4), ("top", .6), ("bottom", .8)):
        result = evidence.boundary_interval(side, 1, 1, 2)
        assert result.mean.max() == pytest.approx(expected)
        assert result.expected == 4
        assert result.observed.max() == result.expected
        assert result.response.max() == pytest.approx(expected * 4)


def test_interval_rejects_covered_out_of_range_probabilities():
    boundary = np.zeros((4, 24, 24))
    boundary[2, 10, 10] = np.nan
    with pytest.raises(ValueError, match="boundaries"):
        extract(np.zeros((24, 24)), boundary)
