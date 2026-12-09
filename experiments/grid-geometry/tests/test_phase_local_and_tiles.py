"""Numeric consensus regression without local rectangle reconstruction."""
import pytest

from grid_geometry.recognition.lattice_consensus import _consensus_coordinates, periodic_distance
from grid_geometry.recognition.tile_layout import tile_starts


def test_source_coordinate_periodic_alignment_and_conflicts():
    coordinates = {
        0: ((12., 4.), (12., 8.)),
        1: ((12., 52.), (12., 32.)),
        2: ((12., 9.), (12., 8.)),
    }
    result = _consensus_coordinates(coordinates, lambda index, axis: 1., 3)
    assert result.inliers == (0, 1)
    assert result.rejected == (2,)
    assert result.pitch_x == pytest.approx(12)
    assert periodic_distance(result.origin_x, 4, 12) == pytest.approx(0)
    assert _consensus_coordinates({}, lambda index, axis: 1., 1) is None
    assert tile_starts(1000, 384, 96)[-1] == 616
