"""Occupancy confidence and acceptance for a single consensus rectangle."""
from dataclasses import replace

import numpy as np
import pytest

from grid_geometry.recognition.boundary_consensus import (
    BoundaryConsensusResult,
    BoundaryRectangle,
    BoundaryVote,
    SideConsensus,
)
from grid_geometry.recognition.boundary_snap import snap_boundary
from grid_geometry.recognition.boundary_validation import (
    BoundaryAcceptanceSettings,
    BoundaryGeometrySettings,
    measure_boundary_occupancy,
    validate_boundary_rectangle,
    validate_boundary_geometry,
)
from grid_geometry.recognition.global_geometry import fuse_occupancy
from grid_geometry.recognition.tiles import TileObservation


SOURCE_BOX = (0, 0, 12, 12)


def _consensus(box=(2, 2, 10, 10), *, outlier=False):
    x0, y0, x1, y1 = box
    sides = {}
    for side, position in zip(("left", "right", "top", "bottom"), (x0, x1, y0, y1)):
        snapped = snap_boundary(position, origin=0, pitch=1)
        votes = (BoundaryVote(0, snapped),)
        disagreement = 0
        if outlier and side == "left":
            votes += (
                BoundaryVote(1, snapped),
                BoundaryVote(2, snap_boundary(position + 1, origin=0, pitch=1)),
            )
            disagreement = 1
        sides[side] = SideConsensus(
            side=side,
            votes=votes,
            mode_indices=(snapped.lattice_index,),
            physical_position=position,
            lattice_coordinate=snapped.lattice_coordinate,
            disagreement=disagreement,
            failed_chains=0,
            duplicate_votes=0,
        )
    rectangle = BoundaryRectangle((x0, x1), (y0, y1), box, box)
    return BoundaryConsensusResult(sides, rectangle, ())


def _occupancy():
    values = np.zeros((12, 12))
    values[2:10, 2:10] = 1.0
    return values


def _validate(consensus, values=None, weights=None, **kwargs):
    return validate_boundary_rectangle(
        consensus,
        _occupancy() if values is None else values,
        np.ones((12, 12)) if weights is None else weights,
        source_box=SOURCE_BOX,
        **kwargs,
    )


def test_perfect_rectangle():
    result = _validate(_consensus())
    assert result.accepted
    assert result.reasons == ()
    assert result.occupancy.rectangle_area == 64
    assert result.occupancy.observed_area == 64
    assert result.occupancy.interior_mass == result.occupancy.total_mass == 64
    assert result.occupancy.interior_confidence == result.occupancy.explained_fraction == result.occupancy.coverage == 1


def test_smaller_rectangle_detected_by_explained_fraction():
    result = _validate(_consensus((4, 4, 8, 8)))
    assert not result.accepted
    assert result.reasons == ("insufficient_explained_occupancy",)
    assert result.occupancy.interior_confidence == 1
    assert result.occupancy.explained_fraction == 0.25


def test_larger_rectangle_detected_by_interior_confidence():
    result = _validate(_consensus(SOURCE_BOX))
    assert result.reasons == ("insufficient_interior_occupancy",)
    assert result.occupancy.interior_confidence == pytest.approx(64 / 144)
    assert result.occupancy.explained_fraction == 1


def test_unknown_pixels_do_not_count_as_evidence():
    values = _occupancy()
    weights = np.ones_like(values)
    weights[2:6, 2:10] = 0
    values[weights == 0] = np.nan
    result = _validate(_consensus(), values, weights)
    assert not result.accepted
    assert result.reasons == ("insufficient_coverage", "insufficient_interior_occupancy")
    assert result.occupancy.coverage == result.occupancy.interior_confidence == 0.5
    assert result.occupancy.explained_fraction == 1


def test_outside_raster_is_unknown_not_clipped_from_denominator():
    result = measure_boundary_occupancy(
        np.ones((4, 4)), np.ones((4, 4)),
        source_box=(10, 20, 14, 24), rectangle_box=(8, 20, 14, 24),
    )
    assert result.rectangle_area == 24
    assert result.observed_area == result.interior_mass == 16
    assert result.coverage == pytest.approx(2 / 3)


def test_fractional_rectangle_with_anisotropic_source_transform():
    # Each raster pixel has source area 2 * 3 = 6. The rectangle covers
    # half of each column and three quarters of each row (3/8 per pixel).
    result = measure_boundary_occupancy(
        np.array([[1.0, 0.5], [0.0, 0.5]]), np.ones((2, 2)),
        source_box=(10, 20, 14, 26), rectangle_box=(11, 20.75, 13, 25.25),
    )
    assert result.rectangle_area == result.observed_area == 9
    assert result.interior_mass == pytest.approx(4.5)
    assert result.total_mass == 12
    assert result.coverage == 1
    assert result.interior_confidence == 0.5
    assert result.explained_fraction == 0.375


def test_physical_box_not_snapped_lattice_box():
    consensus = _consensus()
    consensus = replace(consensus, rectangle=replace(consensus.rectangle, physical_box=(2.5, 2, 9.5, 10)))
    result = _validate(consensus)
    assert result.occupancy.rectangle_area == 56
    assert result.occupancy.interior_confidence == 1
    assert result.occupancy.explained_fraction == 0.875


def test_fused_overlapping_observations_count_area_once():
    observations = []
    for probability in (0.8, 1.0):
        fields = np.zeros((9, 12, 12))
        fields[4] = _occupancy() * probability
        observations.append(TileObservation((0, 0, 12, 12), None, False, fields=fields))
    probabilities, weights = fuse_occupancy(observations, (12, 12))
    result = _validate(_consensus(), probabilities[0], weights)
    assert result.accepted
    assert result.occupancy.observed_area == 64
    assert result.occupancy.interior_mass == pytest.approx(64 * 0.9)
    assert result.occupancy.explained_fraction == 1


def test_disagreement_rejects_but_retains_candidate():
    consensus = _consensus(outlier=True)
    result = _validate(consensus)
    assert result.consensus is consensus
    assert result.reasons == ("boundary_disagreement",)
    assert result.occupancy.coverage == 1
    assert _validate(consensus, settings=BoundaryAcceptanceSettings(max_total_disagreement=1)).accepted


def test_missing_and_ambiguous_consensus_do_not_require_fusion():
    for reason in ("missing_left_boundary", "ambiguous_right_boundary", "ambiguous_lattice"):
        consensus = BoundaryConsensusResult({}, None, (reason,))
        result = validate_boundary_rectangle(consensus, None, None, source_box=None)
        assert not result.accepted
        assert result.occupancy is None
        assert result.reasons == (reason,)


def test_zero_occupancy_has_undefined_explained_fraction():
    result = _validate(_consensus(), np.zeros((12, 12)))
    assert result.occupancy.explained_fraction is None
    assert result.reasons == ("insufficient_interior_occupancy", "insufficient_explained_occupancy")


def test_entirely_unobserved_rectangle():
    result = _validate(_consensus(), np.full((12, 12), np.nan), np.zeros((12, 12)))
    assert result.occupancy.coverage == 0
    assert result.occupancy.interior_confidence == 0
    assert result.occupancy.explained_fraction is None
    assert not result.accepted


@pytest.mark.parametrize("kwargs", [
    {"max_total_disagreement": -1},
    {"max_total_disagreement": 1.0},
    {"min_interior_occupancy": 0},
    {"min_explained_fraction": 1.1},
    {"min_coverage": float("nan")},
])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        BoundaryAcceptanceSettings(**kwargs)


@pytest.mark.parametrize("values, weights", [
    (np.ones((2, 2)), np.ones((3, 3))),
    (np.full((2, 2), np.nan), np.ones((2, 2))),
    (np.full((2, 2), 1.1), np.ones((2, 2))),
    (np.ones((2, 2)), np.full((2, 2), -1.0)),
])
def test_invalid_fused_evidence(values, weights):
    with pytest.raises(ValueError):
        measure_boundary_occupancy(values, weights, source_box=(0, 0, 2, 2), rectangle_box=(0, 0, 2, 2))


def test_geometry_acceptance_without_occupancy():
    result = validate_boundary_geometry(_consensus())
    assert result.accepted and result.occupancy is None
    assert result.reasons == ()
    result = validate_boundary_geometry(_consensus(outlier=True))
    assert not result.accepted and result.reasons == ("boundary_disagreement",)
    assert result.consensus.rectangle is not None
    assert validate_boundary_geometry(
        _consensus(outlier=True), settings=BoundaryGeometrySettings(max_total_disagreement=1),
    ).accepted


@pytest.mark.parametrize("reason", ["missing_lattice", "ambiguous_lattice", "missing_top_boundary", "ambiguous_left_boundary"])
def test_geometry_acceptance_preserves_unresolved_consensus_reasons(reason):
    result = validate_boundary_geometry(BoundaryConsensusResult({}, None, (reason,)))
    assert not result.accepted and result.occupancy is None
    assert result.reasons == (reason,)


def test_geometry_acceptance_rejects_invalid_rectangle_and_unknown_disagreement():
    consensus = _consensus()
    invalid = replace(consensus, rectangle=replace(consensus.rectangle, x_indices=(2, 2)))
    assert validate_boundary_geometry(invalid).reasons == ("invalid_rectangle",)
    invalid = replace(consensus, rectangle=replace(consensus.rectangle, physical_box=(2, 2, 1, 10)))
    assert validate_boundary_geometry(invalid).reasons == ("invalid_rectangle",)
    unresolved = replace(consensus, sides={})
    assert validate_boundary_geometry(unresolved).reasons == ("unresolved_boundary_consensus",)
    with pytest.raises(ValueError, match="nonnegative integer"):
        BoundaryGeometrySettings(max_total_disagreement=-1)
