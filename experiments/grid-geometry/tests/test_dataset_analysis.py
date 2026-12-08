"""Tests for fraction histogram endpoint handling."""
from grid_geometry.dataset.analysis import bounded_values


def test_bounded_values_clamps_only_negligible_excursions():
    assert bounded_values([-1e-10, 0.5, 1 + 1e-10, -0.01, 1.01, None]) == [
        0.0, 0.5, 1.0, -0.01, 1.01,
    ]
