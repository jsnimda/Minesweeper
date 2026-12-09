"""Boundary-first reconstruction on controlled terminal measurements."""
from dataclasses import replace

import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition.phase_evidence import compact_oracle

from grid_geometry.recognition.adaptive_search import SourceLattice
from grid_geometry.recognition.boundary_consensus import reconstruct_boundary_consensus
from grid_geometry.recognition.boundary_planning import BoundaryTilePlan
from grid_geometry.recognition.boundary_search import (
    BoundarySearchAttempt,
    BoundarySearchChain,
    BoundarySearchObservation,
    BoundarySearchResult,
    search_boundaries,
)
from grid_geometry.recognition.boundary_snap import BoundaryPeak
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.lattice_consensus import LatticeConsensus


LATTICE = SourceLattice(2.0, 3.0, 10.0, 20.0)
SIDES = ("left", "right", "top", "bottom")
COMPLETE = (
    ("left", 12.4, 0),
    ("right", 112.3, 0),
    ("top", 23.2, 0),
    ("bottom", 143.1, 0),
)


def _result(entries):
    """Fabricate terminal records; the integration test checks real transforms."""
    count = max((index for _, _, index in entries), default=-1) + 1
    image = Image.new("RGB", (max(1, count) * 40, 40))
    prepared = prepare_observations(image, (0, 0, image.width, image.height), tile_size=(40, 40), overlap=0)
    observations = tuple(BoundarySearchObservation(tile, None) for tile in prepared.tiles[:count])
    chains = []
    for side, position, index in entries:
        peak = None if position is None else BoundaryPeak(side, 20.5, 18.0, 40, 20)
        chains.append(BoundarySearchChain(
            initial_index=index,
            side=side,
            attempts=(BoundarySearchAttempt(index, peak, None),),
            status="movement_limit" if position is None else "recovered",
            source_position=position,
        ))
    return BoundarySearchResult(observations, tuple(chains), tuple(range(count)), 0, 0, 0)


def test_complete_rectangle_preserves_both_coordinate_systems():
    result = reconstruct_boundary_consensus(_result(COMPLETE), LATTICE)
    rectangle = result.rectangle
    assert result.reasons == ()
    assert rectangle.x_indices == (1, 11)
    assert rectangle.y_indices == (1, 7)
    assert (rectangle.columns, rectangle.rows) == (10, 6)
    assert rectangle.lattice_box == (12.0, 23.0, 112.0, 143.0)
    assert rectangle.physical_box == pytest.approx((12.4, 23.2, 112.3, 143.1))
    assert result.total_disagreement == result.mean_disagreement == 0
    assert result.vote_count == 4
    assert result.sides["left"].agreement_fraction == 1.0


def test_unique_mode_ignores_outlier_for_physical_position_but_counts_disagreement():
    entries = COMPLETE + (("left", 11.7, 1), ("left", 12.8, 2), ("left", 52.2, 3))
    result = reconstruct_boundary_consensus(_result(entries), LATTICE)
    left = result.sides["left"]
    assert left.lattice_index == 1
    assert left.physical_position == pytest.approx(12.4)
    assert left.disagreement == 4
    assert left.vote_count == 4
    assert left.mean_disagreement == 1.0
    assert left.agreement_fraction == 0.75
    assert result.total_disagreement == 4
    assert result.mean_disagreement == pytest.approx(4 / 7)
    assert result.rectangle.columns == 10


def test_even_number_of_agreeing_votes_uses_continuous_median():
    result = reconstruct_boundary_consensus(_result(COMPLETE + (("left", 11.2, 1),)), LATTICE)
    assert result.sides["left"].physical_position == pytest.approx(11.8)


def test_duplicate_terminal_observation_cannot_break_tie():
    search = _result(COMPLETE + (("left", 22.2, 1),))
    # Distinct initial chains reached the same terminal observation.
    duplicate = replace(search.chains[0], initial_index=1)
    result = reconstruct_boundary_consensus(replace(search, chains=search.chains + (duplicate,)), LATTICE)
    left = result.sides["left"]
    assert left.mode_indices == (1, 2)
    assert left.status == "ambiguous"
    assert left.vote_count == 2
    assert left.duplicate_votes == 1
    assert left.disagreement is None
    assert result.rectangle is None
    assert result.reasons == ("ambiguous_left_boundary",)
    assert result.total_disagreement is None
    assert result.mean_disagreement is None


def test_duplicate_observation_can_still_vote_for_different_sides():
    search = _result(COMPLETE + (COMPLETE[0], COMPLETE[1]))
    result = reconstruct_boundary_consensus(search, LATTICE)
    assert result.vote_count == 4
    assert result.sides["left"].duplicate_votes == 1
    assert result.sides["right"].duplicate_votes == 1
    assert result.rectangle is not None


def test_failed_chains_never_vote_even_with_earlier_peaks():
    search = _result(COMPLETE[:3] + (("bottom", None, 1), ("left", None, 1)))
    failed_bottom = replace(search.chains[3], attempts=(
        BoundarySearchAttempt(1, BoundaryPeak("bottom", 39.5, 30.0, 40, 30), "bottom"),
    ))
    search = replace(search, chains=search.chains[:3] + (failed_bottom, search.chains[4]))
    result = reconstruct_boundary_consensus(search, LATTICE)
    assert result.sides["bottom"].status == "missing"
    assert result.sides["bottom"].failed_chains == 1
    assert result.sides["left"].failed_chains == 1
    assert result.sides["left"].vote_count == 1
    assert result.rectangle is None
    assert result.reasons == ("missing_bottom_boundary",)
    assert result.total_disagreement is None


def test_group_resolved_chains_are_skipped_not_failed_or_voted():
    search = _result(COMPLETE + (("left", None, 1), ("left", None, 2)))
    skipped = replace(search.chains[-1], status="group_resolved")
    result = reconstruct_boundary_consensus(
        replace(search, chains=search.chains[:-1] + (skipped,)),
        LATTICE,
    )
    left = result.sides["left"]
    assert left.skipped_chains == 1
    assert left.failed_chains == 1
    assert left.vote_count == 1
    assert result.rectangle is not None


def test_earlier_successful_chain_attempt_is_not_an_extra_vote():
    search = _result(COMPLETE + (("left", 12.1, 1),))
    chain = replace(search.chains[-1], initial_index=0, attempts=(
        BoundarySearchAttempt(0, BoundaryPeak("left", 1.5, 20.0, 40, 20), "left"),
        search.chains[-1].attempts[-1],
    ))
    result = reconstruct_boundary_consensus(replace(search, chains=search.chains[:-1] + (chain,)), LATTICE)
    assert result.sides["left"].vote_count == 2
    assert result.sides["left"].disagreement == 0


@pytest.mark.parametrize("position", [12.0, 2.0])
def test_zero_or_negative_rectangle_rejected(position):
    entries = (COMPLETE[0], ("right", position, 0), *COMPLETE[2:])
    result = reconstruct_boundary_consensus(_result(entries), LATTICE)
    assert result.rectangle is None
    assert result.reasons == ("invalid_rectangle",)
    assert result.total_disagreement == 0


def test_missing_and_ambiguous_lattice():
    search = _result(COMPLETE)
    assert reconstruct_boundary_consensus(search, None).reasons == ("missing_lattice",)
    lattice = LatticeConsensus(10.0, 20.0, 2.0, 3.0, (0,), (), True)
    assert reconstruct_boundary_consensus(search, lattice).reasons == ("ambiguous_lattice",)
    resolved = reconstruct_boundary_consensus(search, replace(lattice, ambiguous=False))
    assert resolved.rectangle.columns == 10


def test_negative_indices_and_half_pitch_ties():
    entries = (("left", -13.0, 0), *COMPLETE[1:])
    result = reconstruct_boundary_consensus(_result(entries), LATTICE)
    assert result.rectangle.x_indices == (-1, 11)
    assert result.rectangle.columns == 12
    assert result.sides["left"].votes[0].snapped.residual_cells == -0.5


def test_no_votes_reports_all_missing():
    result = reconstruct_boundary_consensus(_result(()), LATTICE)
    assert result.rectangle is None
    assert result.reasons == tuple(f"missing_{side}_boundary" for side in SIDES)
    assert result.vote_count == 0
    assert result.mean_disagreement is None


def test_invalid_lattice_and_conflicting_duplicate_raise():
    search = _result(COMPLETE)
    with pytest.raises(ValueError, match="invalid source lattice"):
        reconstruct_boundary_consensus(search, replace(LATTICE, pitch_y=0))
    with pytest.raises(ValueError, match="conflicting measurements"):
        reconstruct_boundary_consensus(_result(COMPLETE + (("left", 12.5, 0),)), LATTICE)
    malformed = replace(search.chains[0], attempts=())
    with pytest.raises(ValueError, match="terminal measurement"):
        reconstruct_boundary_consensus(replace(search, chains=(malformed,)), LATTICE)


def test_actual_search_positions_snap_in_source_coordinates():
    image = Image.new("RGB", (200, 200))
    prepared = prepare_observations(image, (40, 60, 120, 140), scale=0.5, tile_size=(40, 40), overlap=0)
    plan = BoundaryTilePlan(prepared, (SIDES,))
    fields = np.zeros((9, 40, 40), dtype=np.float32)
    fields[5, 5:35, 8] = 0.9
    fields[6, 5:35, 28] = 0.9
    fields[7, 8, 5:35] = 0.9
    fields[8, 28, 5:35] = 0.9
    search = search_boundaries(image, plan, compact_oracle(lambda _: fields), scale=0.5)
    lattice = SourceLattice(6.0, 6.0, 10.0, 10.0)
    result = reconstruct_boundary_consensus(search, lattice)
    assert search.model_calls == 1
    assert result.rectangle.physical_box == pytest.approx((57.0, 77.0, 97.0, 117.0))
    assert result.rectangle.lattice_box == (56.0, 76.0, 96.0, 116.0)
    assert (result.rectangle.columns, result.rectangle.rows) == (4, 4)
    assert result.total_disagreement == 0
