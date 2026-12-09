"""Structural acceptance of a single consensus rectangle."""
from dataclasses import replace

import pytest

from grid_geometry.recognition.boundary_consensus import (
    BoundaryConsensusResult,
    BoundaryRectangle,
    BoundaryVote,
    SideConsensus,
)
from grid_geometry.recognition.boundary_snap import snap_boundary
from grid_geometry.recognition.boundary_validation import (
    BoundaryGeometrySettings,
    validate_boundary_geometry,
)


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


def test_geometry_acceptance_without_occupancy():
    result = validate_boundary_geometry(_consensus())
    assert result.accepted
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
    assert not result.accepted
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
