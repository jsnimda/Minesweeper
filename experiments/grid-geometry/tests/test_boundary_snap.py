"""Direct boundary projections and discrete lattice indices on controlled maps."""
import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition.boundary_snap import extract_boundary_peak, snap_boundary


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_directional_projection(side):
    values = np.zeros((24, 40))
    if side in ("left", "right"):
        values[3:15, 17] = 0.9
        values[3:15, 18] = 0.3
    else:
        values[17, 3:15] = 0.9
        values[18, 3:15] = 0.3
    peak = extract_boundary_peak(values, side)
    assert peak.side == side
    assert peak.physical_position == pytest.approx(17.6)
    assert peak.response == pytest.approx(10.8)
    assert peak.observed_pixels == (24 if side in ("left", "right") else 40)
    assert peak.supporting_pixels == 12


def test_exact_targets_keep_physical_coordinates_distinct_from_lattice_edges():
    geometry = PhaseGeometry(15.5, 17.5, 16.0, 20.0, (16.1, 18.2, 79.7, 77.1))
    targets, _, known = phase_targets((96, 96), geometry)
    for channel, side, physical, origin, pitch, expected in (
        (5, "left", 16.1, 15.5, 16.0, 0),
        (6, "right", 79.7, 15.5, 16.0, 4),
        (7, "top", 18.2, 17.5, 20.0, 0),
        (8, "bottom", 77.1, 17.5, 20.0, 3),
    ):
        peak = extract_boundary_peak(targets[channel], side, known_mask=known)
        assert peak.physical_position == pytest.approx(physical, abs=0.15)
        snapped = snap_boundary(peak.physical_position, origin=origin, pitch=pitch)
        assert snapped.lattice_index == expected
        assert snapped.lattice_coordinate == origin + expected * pitch
        assert snapped.physical_position == peak.physical_position
        assert snapped.residual_cells != 0


def test_crop_edge_does_not_create_missing_physical_boundary():
    geometry = PhaseGeometry(-15.5, 5.5, 16.0, 16.0, (-15.5, 5.5, 80.5, 53.5))
    targets, _, known = phase_targets((64, 64), geometry)
    assert extract_boundary_peak(targets[5], "left", known_mask=known) is None
    assert extract_boundary_peak(targets[6], "right", known_mask=known) is None
    assert extract_boundary_peak(targets[7], "top", known_mask=known).physical_position == 5.5
    assert extract_boundary_peak(targets[8], "bottom", known_mask=known).physical_position == 53.5


def test_unknown_pixels_ignored_in_projection_and_support():
    values = np.zeros((12, 20))
    known = np.ones_like(values, dtype=bool)
    known[:, :4] = False
    known[:3, 10] = False
    values[:, :4] = np.inf
    values[:3, 10] = np.nan
    values[3:, 10] = 0.8
    peak = extract_boundary_peak(values, "left", known_mask=known)
    assert peak.physical_position == 10.5
    assert peak.response == pytest.approx(7.2)
    assert peak.supporting_pixels == peak.observed_pixels == 9
    assert extract_boundary_peak(values, "left", known_mask=np.zeros_like(known)) is None
    assert np.isinf(values[0, 0]) and np.isnan(values[0, 10])


def test_no_vote_for_weak_map_or_isolated_pixel():
    values = np.full((20, 30), 0.1)
    values[8, 10] = 1.0
    assert extract_boundary_peak(values, "right") is None
    values[9, 10] = 0.7
    assert extract_boundary_peak(values, "right").physical_position == pytest.approx(10.5)
    assert extract_boundary_peak(values, "right", min_support_pixels=3) is None
    assert extract_boundary_peak(values, "right", min_probability=0.9) is None


def test_raw_sum_prefers_longer_supported_ridge():
    values = np.zeros((32, 48))
    values[1:5, 10] = 1.0
    values[1:21, 30] = 0.7
    assert extract_boundary_peak(values, "left").physical_position == 30.5


def test_two_adjacent_equal_peaks_refine_to_midpoint():
    values = np.zeros((12, 20))
    values[:, 8:10] = 0.8
    peak = extract_boundary_peak(values, "left")
    assert peak.physical_position == 9.0
    assert peak.response == pytest.approx(9.6)
    known = np.ones_like(values, dtype=bool)
    known[0, 8] = known[1, 9] = False
    assert extract_boundary_peak(values, "left", known_mask=known) is None


@pytest.mark.parametrize("columns", [(2, 15), (8, 9, 10)])
def test_ambiguous_ties_have_no_measurement(columns):
    values = np.zeros((12, 20))
    values[:, list(columns)] = 0.8
    assert extract_boundary_peak(values, "left") is None
    assert extract_boundary_peak(np.ones_like(values), "left") is None


def test_edge_peak_is_retained_for_later_adaptive_search():
    values = np.zeros((12, 20))
    values[:, 0] = 0.8
    assert extract_boundary_peak(values, "left").physical_position == 0.5
    values[:, 0] = 0.0
    values[:, -1] = 0.8
    assert extract_boundary_peak(values, "right").physical_position == 19.5


@pytest.mark.parametrize("position, expected", [(1.0, 0), (6.0, 1), (-4.0, 0), (-4.1, -1), (26.0, 3)])
def test_snap_uses_greater_index_on_half_pitch_ties(position, expected):
    result = snap_boundary(position, origin=1.0, pitch=10.0)
    assert result.lattice_index == expected
    assert result.lattice_coordinate == 1.0 + expected * 10.0
    assert result.residual_cells == pytest.approx((position - result.lattice_coordinate) / 10.0)
    assert result.physical_position == position


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.01, 1.01])
def test_invalid_known_probabilities(value):
    values = np.zeros((12, 20))
    values[0, 0] = value
    with pytest.raises(ValueError, match="probabilities"):
        extract_boundary_peak(values, "left")


def test_invalid_extraction_arguments():
    values = np.zeros((12, 20))
    with pytest.raises(ValueError, match="side"):
        extract_boundary_peak(values, "x")
    with pytest.raises(ValueError, match="two-dimensional"):
        extract_boundary_peak(values[0], "left")
    with pytest.raises(ValueError, match="known_mask"):
        extract_boundary_peak(values, "left", known_mask=np.ones_like(values))
    with pytest.raises(ValueError, match="known_mask"):
        extract_boundary_peak(values, "left", known_mask=np.ones((20, 12), dtype=bool))
    with pytest.raises(ValueError, match="min_probability"):
        extract_boundary_peak(values, "left", min_probability=0)
    with pytest.raises(ValueError, match="min_support_pixels"):
        extract_boundary_peak(values, "left", min_support_pixels=0)


@pytest.mark.parametrize("position, origin, pitch", [(0, 0, 0), (0, 0, -1), (np.nan, 0, 1), (0, np.inf, 1), (0, 0, np.inf)])
def test_invalid_lattice_arguments(position, origin, pitch):
    with pytest.raises(ValueError, match="finite"):
        snap_boundary(position, origin=origin, pitch=pitch)
