import numpy as np

from grid_geometry.dataset.targets import PhaseGeometry, critical_occupancy_mask


def test_complete_board_fractional_sides_and_anisotropic_pitches():
    geometry = PhaseGeometry(0, 0, 2, 3, (3.25, 4.25, 9.25, 12.25))
    known = np.ones((18, 15), dtype=bool)
    critical = critical_occupancy_mask((15, 18), geometry, known)
    x = np.arange(15) + .5
    y = np.arange(18) + .5
    vertical = (((abs(x - 3.25) <= 2) | (abs(x - 9.25) <= 2))[None, :]
                & ((y >= 4.25) & (y <= 12.25))[:, None])
    horizontal = (((abs(y - 4.25) <= 3) | (abs(y - 12.25) <= 3))[:, None]
                  & ((x >= 3.25) & (x <= 9.25))[None, :])
    assert np.array_equal(critical, vertical | horizontal)
    noncritical = known & ~critical
    assert not (critical & noncritical).any()
    assert np.array_equal(critical | noncritical, known)


def test_crops_and_negative_have_only_observable_physical_sides():
    geometry = PhaseGeometry(0, 0, 2, 3, (3.25, 4.25, 9.25, 12.25))
    known = np.ones((18, 15), dtype=bool)
    assert not critical_occupancy_mask((15, 18), None, known).any()
    assert not critical_occupancy_mask((15, 18), geometry, known, (5, 6, 8, 11)).any()
    side = critical_occupancy_mask((15, 18), geometry, known, (3, 6, 8, 11))
    assert side.any()
    assert not side[:, 6:].any()
    corner = critical_occupancy_mask((15, 18), geometry, known, (3, 4, 8, 11))
    assert corner.sum() > side.sum()
    assert not corner[:4].any()


def test_unknown_padding_and_unobservable_side_pixels_are_excluded():
    geometry = PhaseGeometry(0, 0, 2, 3, (3.25, 4.25, 9.25, 12.25))
    known = np.ones((18, 15), dtype=bool)
    known[:, :4] = False
    critical = critical_occupancy_mask((15, 18), geometry, known)
    assert not (critical & ~known).any()
    # The nearest pixel to the left side is unknown, so its strip is absent.
    assert not critical[7:9, :6].any()
    # The observable bottom side still contributes where its strip overlaps.
    assert critical[9, 4:6].all()
