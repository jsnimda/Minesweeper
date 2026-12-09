"""Joint rectangle proposals and scoring from independent nine-channel evidence."""
import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition.global_geometry import BoundarySettings, RectangularSettings
from grid_geometry.recognition.joint_boundary import (
    ReconstructionSettings,
    extract_evidence,
    reconstruct,
)


def fixture(*, known=None, boundary=True):
    size = (64, 64)
    geometry = PhaseGeometry(8.25, 8.25, 8, 8, (8.75, 8.75, 40.75, 40.75))
    targets, _, _ = phase_targets(size, geometry)
    if known is None:
        known = np.ones((64, 64), dtype=bool)
    maps = targets[5:] if boundary else np.zeros((4, 64, 64))
    evidence = extract_evidence(
        targets[4],
        maps,
        known,
        pitch_x=geometry.pitch_x,
        pitch_y=geometry.pitch_y,
        origin_x=geometry.origin_x,
        origin_y=geometry.origin_y,
        domain=(0, 0, 64, 64),
    )
    return evidence


def test_exact_target_rectangle_and_physical_positions():
    result = reconstruct(fixture())
    assert result.status == "complete"
    h = result.hypothesis
    assert h.indices == (0, 0, 4, 4)
    assert h.edges == pytest.approx((8.25, 8.25, 40.25, 40.25))
    assert (h.rows, h.columns) == (4, 4)
    assert h.occupancy_score > .8
    assert h.boundary_score > 0
    for name, physical in (("left", 8.75), ("top", 8.75), ("right", 40.75), ("bottom", 40.75)):
        assert h.sides[name].physical_position == pytest.approx(physical, abs=1)
        assert h.sides[name].observed > 0
    assert result.alternative is not None
    assert result.score_margin >= 0


def test_occupancy_only_and_negative_fields():
    result = reconstruct(fixture(boundary=False))
    assert result.status == "complete"
    assert result.hypothesis.indices == (0, 0, 4, 4)
    assert result.hypothesis.boundary_score == 0
    assert all(side.physical_position is None for side in result.hypothesis.sides.values())
    values = np.zeros((32, 32))
    evidence = extract_evidence(values, np.zeros((4, 32, 32)), np.ones((32, 32), bool),
                                pitch_x=8, pitch_y=8, origin_x=0, origin_y=0, domain=(0, 0, 32, 32))
    assert reconstruct(evidence).status == "no_evidence"


def test_boundary_proposals_independent_of_occupancy():
    values = np.zeros((64, 64))
    values[16:32, 16:32] = 1
    maps = np.zeros((4, 64, 64))
    maps[1, 16:32, 48] = 1
    evidence = extract_evidence(values, maps, np.ones((64, 64), bool), pitch_x=8, pitch_y=8,
                                origin_x=0, origin_y=0, domain=(0, 0, 64, 64))
    result = reconstruct(evidence)
    far = next(c for c in result.candidates["right"] if c.index == 6)
    assert "boundary" in far.sources
    assert far.occupancy_support == 0
    assert result.status == "complete"


def test_partial_known_coverage_does_not_claim_hidden_sides():
    known = np.zeros((64, 64), bool)
    known[16:36, 16:36] = True
    result = reconstruct(fixture(known=known))
    assert result.status == "complete"
    assert result.hypothesis.interior_coverage < 1
    assert any(side.physical_position is None for side in result.hypothesis.sides.values())
    for candidates in result.candidates.values():
        assert any("visible_extent" in c.sources for c in candidates)


def test_cache_equivalence_and_determinism():
    evidence = fixture()
    cached = reconstruct(evidence)
    uncached = reconstruct(evidence, cache=False)
    again = reconstruct(evidence)
    assert cached.status == uncached.status == again.status == "complete"
    assert cached.hypothesis.indices == uncached.hypothesis.indices == again.hypothesis.indices
    assert cached.hypothesis.score == pytest.approx(uncached.hypothesis.score)
    assert cached.diagnostics["cache_hits"] > 0
    for side, candidates in cached.candidates.items():
        assert len({c.index for c in candidates}) == len(candidates)
        assert all(c.sources for c in candidates)


def test_limits_are_explicit_and_settings_validated():
    with pytest.raises(ValueError):
        ReconstructionSettings(candidates_per_source=0)
    evidence = fixture()
    result = reconstruct(evidence, rectangular_settings=RectangularSettings(max_search_work=10))
    assert result.status == "incomplete"
    assert result.hypothesis is None
    assert result.diagnostics["work"] <= 10
    with pytest.raises(ValueError, match="tolerance"):
        reconstruct(evidence, boundary_settings=BoundarySettings(max_residual_cells=.2))


def test_coverage_penalizes_unobserved_boundary_and_shared_position():
    values = np.zeros((32, 32))
    values[8:24, 8:24] = 1
    maps = np.zeros((4, 32, 32))
    maps[0, 8:16, 8] = 1
    maps[0, 16:24, 9] = 1
    known = np.ones((32, 32), bool)
    known[12, 8] = False
    evidence = extract_evidence(values, maps, known, pitch_x=8, pitch_y=8, origin_x=0, origin_y=0,
                                domain=(0, 0, 32, 32))
    result = reconstruct(evidence)
    assert result.status == "complete"
    h = result.hypothesis
    if h.indices == (1, 1, 3, 3):
        assert h.sides["left"].score < 1
        assert h.sides["left"].observed <= h.sides["left"].expected


def test_soft_iou_penalizes_small_and_large_rectangles():
    result = reconstruct(fixture(boundary=False))
    best = result.hypothesis
    assert best.occupancy_score > result.alternative.occupancy_score
    assert best.explained_occupancy_fraction == pytest.approx(1, abs=.04)
    assert best.unexplained_exterior_occupancy >= 0
    assert best.mean_interior_occupancy is not None
    assert best.interior_observed_area > 0


def test_unknown_padding_and_unobserved_values_do_not_add_empty_evidence():
    known = np.zeros((64, 64), bool)
    known[8:48, 8:48] = True
    result = reconstruct(fixture(known=known))
    assert result.status == "complete"
    assert 0 < result.hypothesis.interior_coverage <= 1
    assert all(0 <= side.coverage <= 1 for side in result.hypothesis.sides.values())


def test_candidate_budget_and_source_deduplication():
    result = reconstruct(fixture(), settings=ReconstructionSettings(candidates_per_source=1))
    assert result.status == "complete"
    for candidates in result.candidates.values():
        assert sum("boundary" in candidate.sources for candidate in candidates) <= 1
        assert sum("occupancy" in candidate.sources for candidate in candidates) <= 1
        assert len({candidate.index for candidate in candidates}) == len(candidates)


def test_symmetric_disconnected_boards_report_equal_scoring_alternatives():
    values = np.zeros((64, 64))
    values[16:24, 8:16] = 1
    values[16:24, 40:48] = 1
    evidence = extract_evidence(
        values,
        np.zeros((4, 64, 64)),
        np.ones((64, 64), bool),
        pitch_x=8,
        pitch_y=8,
        origin_x=0,
        origin_y=0,
        domain=(0, 0, 64, 64),
    )
    result = reconstruct(evidence)
    assert result.status == "complete"
    assert result.score_margin == pytest.approx(0)
    assert result.tie_count >= 2
    assert result.changed_indices


def test_boundary_proposals_include_underestimated_occupancy_extent():
    values = np.zeros((64, 64))
    values[16:40, 16:32] = 1
    values[16:40, 32:40] = .3
    maps = np.zeros((4, 64, 64))
    maps[0, 16:40, 16] = 1
    maps[1, 16:40, 40] = 1
    maps[2, 16, 16:40] = 1
    maps[3, 40, 16:40] = 1
    evidence = extract_evidence(
        values,
        maps,
        np.ones((64, 64), bool),
        pitch_x=8,
        pitch_y=8,
        origin_x=0,
        origin_y=0,
        domain=(0, 0, 64, 64),
    )
    result = reconstruct(evidence)
    assert result.status == "complete"
    assert any(candidate.index == 5 and "boundary" in candidate.sources
               for candidate in result.candidates["right"])
    assert result.hypothesis.indices == (2, 2, 5, 5)


def conflicting_fields(*, right_boundary_x=16):
    values = np.zeros((32, 32))
    values[8:24, 8:24] = 1
    maps = np.zeros((4, 32, 32))
    maps[0, 8:24, 8] = 1
    maps[1, 8:24, right_boundary_x] = 1
    maps[2, 8, 8:24] = 1
    maps[3, 24, 8:24] = 1
    return values, maps


def reconstruct_fields(values, maps, known=None):
    if known is None:
        known = np.ones(values.shape, dtype=bool)
    height, width = values.shape
    evidence = extract_evidence(
        values,
        maps,
        known,
        pitch_x=8,
        pitch_y=8,
        origin_x=0,
        origin_y=0,
        domain=(0, 0, width, height),
    )
    return reconstruct(evidence)


def test_interior_boundary_competes_with_occupancy_supported_extent():
    values, maps = conflicting_fields()
    result = reconstruct_fields(values, maps)
    assert result.status == "complete"
    by_index = {candidate.index: candidate for candidate in result.candidates["right"]}
    assert "boundary" in by_index[2].sources
    assert "occupancy" in by_index[3].sources
    assert by_index[2].occupancy_support == pytest.approx(0)
    assert by_index[3].boundary_support == pytest.approx(0)

    best = result.hypothesis
    competing = result.side_alternatives["right"]
    assert best.indices == (1, 1, 3, 3)
    assert competing.indices == (1, 1, 2, 3)
    assert best.occupancy_score == pytest.approx(1)
    assert competing.occupancy_score == pytest.approx(.5)
    assert competing.boundary_score > best.boundary_score
    assert competing.sides["right"].probability == pytest.approx(1)
    assert competing.sides["right"].transition == pytest.approx(0)
    assert competing.sides["right"].transition_coverage == pytest.approx(1)
    assert competing.unexplained_exterior_occupancy == pytest.approx(128)
    assert result.side_margins["right"] == pytest.approx(best.score - competing.score)
    for hypothesis in (best, competing):
        assert hypothesis.score == pytest.approx(hypothesis.occupancy_score + hypothesis.boundary_score)


def test_weak_boundaries_preserve_occupancy_proposal_and_raw_contradiction():
    values, maps = conflicting_fields(right_boundary_x=24)
    maps[1] = .25
    result = reconstruct_fields(values, maps)
    assert result.status == "complete"
    h = result.hypothesis
    assert h.indices == (1, 1, 3, 3)
    assert "occupancy" in h.candidate_sources["right"]
    side = h.sides["right"]
    assert side.transition == pytest.approx(1)
    assert side.probability == pytest.approx(.25)
    assert side.coverage == pytest.approx(1)
    assert side.signed_evidence == pytest.approx(-.5)
    assert side.score == 0
    assert side.physical_position is None
    assert result.side_alternatives["right"] is not None


def test_wrong_directional_channels_do_not_support_the_correct_sides():
    values, maps = conflicting_fields(right_boundary_x=24)
    maps[[0, 1]] = maps[[1, 0]]
    maps[[2, 3]] = maps[[3, 2]]
    result = reconstruct_fields(values, maps)
    assert result.status == "complete"
    h = result.hypothesis
    assert h.indices == (1, 1, 3, 3)
    assert h.occupancy_score == pytest.approx(1)
    assert h.boundary_score == 0
    for side in h.sides.values():
        assert side.probability == pytest.approx(0)
        assert side.signed_evidence == pytest.approx(-1)
        assert side.physical_position is None


def test_short_boundary_proposal_is_not_mistaken_for_a_full_long_side():
    values = np.zeros((48, 48))
    values[8:40, 8:40] = 1
    maps = np.zeros((4, 48, 48))
    maps[1, 8:16, 40] = 1
    evidence = extract_evidence(
        values,
        maps,
        np.ones(values.shape, dtype=bool),
        pitch_x=8,
        pitch_y=8,
        origin_x=0,
        origin_y=0,
        domain=(0, 0, 48, 48),
    )
    # At x=40.5, one of four observed segments carries the short response.
    measured = evidence.boundary_interval("right", 5, 1, 5, physical_coordinate=40.5)
    assert measured.expected == 16
    assert measured.observed[0] == measured.expected
    assert measured.response[0] == pytest.approx(4)
    assert measured.mean[0] == pytest.approx(.25)
    assert max(0, 2 * measured.mean[0] - 1) == 0
    result = reconstruct(evidence)
    assert result.status == "complete"
    candidate = next(c for c in result.candidates["right"] if c.index == 5)
    assert "boundary" in candidate.sources
    assert "occupancy" in candidate.sources
    assert candidate.boundary_support == pytest.approx(1)
    h = result.hypothesis
    assert h.indices == (1, 1, 5, 5)
    side = h.sides["right"]
    assert side.observed == side.expected
    assert side.coverage == pytest.approx(1)
    # All full-side positive scores tie at zero. The deterministic tie-break
    # selects x=39.5, the lower of the two centers nearest the lattice line.
    # That pixel column is observed and has no response; x=40.5 remains
    # available through the interval measurement above.
    assert side.probability == pytest.approx(0)
    assert side.signed_evidence == pytest.approx(-1)
    assert side.score == 0
    assert side.physical_position is None
