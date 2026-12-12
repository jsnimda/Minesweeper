"""Read-only diagnostics, using real prepared tiles, compact peaks and consensus."""
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from grid_geometry.recognition.adaptive_search import SourceLattice
from grid_geometry.recognition.boundary_consensus import reconstruct_boundary_consensus
from grid_geometry.recognition.boundary_search import BoundarySearchAttempt, BoundarySearchChain, BoundarySearchObservation
from grid_geometry.recognition.boundary_validation import validate_boundary_geometry
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.phase_evidence import CompactPrediction, PhaseProjection
from recognition_lab.inspection.boundary_inspection import (boundary_context, build_boundary_diagnostic,
                                                  describe_boundary, source_overlay)
from recognition_lab.inspection.observation_view import canvas_bounds
from recognition_lab.recognition.state import RecognitionSelection
from tests.support.observations import example, nodes


def prediction(tile, side='bottom', index=20, *, tie=None):
    w, h = tile.image.size
    phase = PhaseProjection(np.ones(w, complex), np.ones(w), np.ones(h, complex), np.ones(h))
    projections = []
    for key in ('left', 'right', 'top', 'bottom'):
        counts = tile.known_mask.sum(axis=0 if key in ('left', 'right') else 1)
        p = np.zeros((3, len(counts)), float); p[1] = counts
        if key == side:
            p[0, index-1:index+2] = [2., 12., 4.]
            p[2, index-1:index+2] = [2, 12, 4]
            if tie is not None:
                p[0, tie] = 12.; p[2, tie] = 12
        projections.append(p)
    return CompactPrediction(phase, tuple(projections), np.array([.7, .2, .8, .1, .9]))


def fixture():
    result, trials, boundary = example()
    compact = result.grids[0].compact_result
    # Three overlapping predicted canvases and a completely unknown retry.
    image = Image.new('RGB', (200, 200))
    def tile(box): return prepare_observations(image, box, scale=.5, tile_size=(40,40)).tiles[0]
    tiles = [tile((-10,20,70,100)), tile((50,40,130,120)),
             tile((100,40,180,120)), tile((10,100,90,180)), tile((240,240,320,320))]
    observations = tuple(BoundarySearchObservation(t, prediction(t, index=i) if i is not None else None)
                         for t, i in zip(tiles, (30, 20, 20, 20, None)))
    def attempt(index, movement=None, group=None):
        return BoundarySearchAttempt(index, observations[index].boundary_peak('bottom'), movement, group)
    def recovered(initial, index, *prior):
        final = attempt(index)
        source = float(tiles[index].input_to_screen((0, final.peak.physical_position))[1])
        return BoundarySearchChain(initial, 'bottom', (*prior, final), 'recovered', source)
    chains = (recovered(0, 1, attempt(0, 'bottom', 'bottom')),
              recovered(2, 2), recovered(3, 3), recovered(0, 1),
              BoundarySearchChain(4, 'bottom', (attempt(4),), 'no_known_pixels'),
              BoundarySearchChain(0, 'bottom', (attempt(0, 'bottom'),), 'group_resolved'),
              BoundarySearchChain(0, 'left', (BoundarySearchAttempt(0, None, 'left', None),), 'movement_limit'))
    boundary = replace(boundary, observations=observations, chains=chains, initial_indices=(0,2,3,4))
    lattice = SourceLattice(0, 0, 20, 20)
    validation = validate_boundary_geometry(reconstruct_boundary_consensus(boundary, lattice))
    trials = tuple(replace(t, observation=replace(t.observation, compact_prediction=prediction(t.prepared))) for t in trials)
    result.grids[0].compact_result = replace(compact, search=replace(compact.search, trials=trials),
                                            boundary_search=boundary, validation=validation,
                                            reasons=validation.reasons)
    state = RecognitionSelection(); state.replace(result)
    return state, nodes(state.snapshot), boundary


def test_original_chain_and_terminal_vote_are_authoritative():
    state, groups, boundary = fixture()
    context = boundary_context(state.snapshot, groups['observations'].id)
    assert context.search is boundary
    assert context.chains('bottom')[0] == (0, boundary.chains[0])
    d = build_boundary_diagnostic(context, 'bottom', chain_index=0, attempt_index=0)
    assert d.attempt is boundary.chains[0].attempts[0]
    assert d.peak is d.attempt.peak and d.recomputed_peak == d.peak
    assert d.attempt.movement == d.attempt.group_movement == 'bottom'
    assert d.vote is None  # intermediate peak is not a vote
    assert d.projection is boundary.observations[0].compact_prediction.boundaries[3]
    assert d.peak_source == pytest.approx(boundary.observations[0].prepared.input_to_screen((0,d.peak.physical_position))[1])
    np.testing.assert_array_equal(d.positions, np.arange(40)+.5)
    np.testing.assert_allclose(d.source_positions, 20+2*d.positions)
    final = build_boundary_diagnostic(context, 'bottom', chain_index=0, attempt_index=1)
    assert final.vote is context.side_consensus('bottom').votes[0]
    assert final.peak_source == pytest.approx(boundary.chains[0].source_position)
    assert final.tile is boundary.observations[1].prepared
    assert final.source_positions[0] == pytest.approx(41.)
    assert final.consensus.disagreement == 3
    assert final.consensus.duplicate_votes == final.consensus.skipped_chains == final.consensus.failed_chains == 1
    assert final.consensus.mode_indices == (4,)
    report = describe_boundary(context, 'bottom', final)
    for fragment in ('scheduled bottom', 'group_resolved', 'no_known_pixels', 'duplicates 1', 'outlier',
                     'total disagreement: None', 'whole 0.7', 'Highest eligible sampled responses'):
        assert fragment in report


def test_source_overlay_uses_each_attempt_transform_and_stored_votes():
    state, groups, boundary = fixture()
    c = boundary_context(state.snapshot, groups['observations'].id)
    d = build_boundary_diagnostic(c, 'bottom', chain_index=0, attempt_index=1)
    overlay = source_overlay(c, d)
    assert overlay.boxes == ((canvas_bounds(boundary.observations[0].prepared), False),
                             (canvas_bounds(boundary.observations[1].prepared), True))
    peak, kind = overlay.lines[0]
    assert kind == 'stored_peak'
    assert peak == pytest.approx((50, d.peak_source, 130, d.peak_source))
    votes = [segment for segment, kind in overlay.lines if kind == 'vote']
    assert len(votes) == 3  # no duplicate or failed votes
    assert [v[1] for v in votes] == [80.,80.,140.]
    assert overlay.lines[-1] == ((10.,80.,180.,80.), 'consensus')
    assert source_overlay(None, None).boxes == ()


def test_selected_trial_diagnostic_never_invents_vote_or_chain():
    state, groups, _ = fixture()
    c = boundary_context(state.snapshot, groups['preliminary'].children[0].id)
    d = build_boundary_diagnostic(c, 'bottom')
    assert d.peak is not None and d.attempt is d.chain is d.vote is None
    assert d.observation_index is None
    assert source_overlay(c, d).lines[0][1] == 'diagnostic_peak'
    assert 'diagnostic extraction only' in describe_boundary(c, 'bottom', d)
    # The preliminary-only failure still has inspectable projections.
    result = state.snapshot.result
    result.grids[0].compact_result = replace(c.compact, boundary_search=None, validation=None)
    state.replace(result)
    groups = nodes(state.snapshot)
    c = boundary_context(state.snapshot, groups['preliminary'].children[0].id)
    assert not c.chains('bottom') and c.side_consensus('bottom') is None
    assert build_boundary_diagnostic(c, 'bottom').peak is not None
    assert boundary_context(state.snapshot, groups['validation'].id) is None


def test_empty_and_missing_consensus_and_stale_selection():
    state, groups, _ = fixture()
    stale = groups['observations'].children[4].id
    c = boundary_context(state.snapshot, stale)
    d = build_boundary_diagnostic(c, 'bottom', chain_index=4, attempt_index=0)
    assert d.projection is d.peak is d.vote is None
    assert not d.eligible.any() and d.peak_status == 'No prediction'
    with pytest.raises(ValueError, match='Chain is unavailable'):
        build_boundary_diagnostic(c, 'left', chain_index=0, attempt_index=0)
    with pytest.raises(ValueError, match='Attempt is unavailable'):
        build_boundary_diagnostic(c, 'bottom', chain_index=0, attempt_index=4)
    result = state.snapshot.result
    result.grids[0].compact_result = replace(c.compact, validation=validate_boundary_geometry(
        reconstruct_boundary_consensus(c.search, None)))
    state.replace(result)
    assert boundary_context(state.snapshot, stale) is None
    c = boundary_context(state.snapshot, nodes(state.snapshot)['observations'].children[1].id)
    d = build_boundary_diagnostic(c, 'bottom')
    assert d.peak is not None and d.vote is d.consensus is None
    assert 'Unavailable: missing_lattice' in describe_boundary(c, 'bottom', d)


@pytest.mark.parametrize('tie, has_peak', [(21, True), (25, False), (None, True)])
def test_extractor_ties_and_subpixel_refinement_are_not_reimplemented(tie, has_peak):
    state, groups, _ = fixture()
    c = boundary_context(state.snapshot, groups['observations'].children[1].id)
    original = c.leaf
    pred = prediction(original.prepared, tie=tie)
    leaf = replace(original, compact_prediction=pred)
    c = replace(c, leaf=leaf)
    before = pred.boundaries[3].copy()
    d = build_boundary_diagnostic(c, 'bottom')
    assert d.recomputed_peak == leaf.boundary_peak('bottom')
    assert (d.peak is not None) == has_peak
    if tie == 21: assert d.peak.physical_position == 21.
    if tie is None: assert d.peak.physical_position == pytest.approx(20.5 + .5*(2-4)/(2-24+4))
    if not has_peak: assert 'Ambiguous' in d.peak_status
    np.testing.assert_array_equal(pred.boundaries[3], before)


def test_stored_missing_peak_is_not_replaced_by_diagnostic_result():
    state, groups, _ = fixture()
    c = boundary_context(state.snapshot, groups['observations'].id)
    chain = c.search.chains[0]
    altered = replace(chain, attempts=(replace(chain.attempts[0], peak=None), *chain.attempts[1:]))
    c = replace(c, compact=replace(c.compact, boundary_search=replace(c.search, chains=(altered, *c.search.chains[1:]))))
    d = build_boundary_diagnostic(c, 'bottom', chain_index=0, attempt_index=0)
    assert d.peak is None and d.recomputed_peak is not None
    assert 'differs from stored peak' in describe_boundary(c, 'bottom', d)
    assert not any(kind.endswith('peak') for _,kind in source_overlay(c,d).lines)


def test_left_channel_half_pixel_transform_and_no_eligible_support():
    state, groups, _ = fixture()
    c = boundary_context(state.snapshot, groups['observations'].children[0].id)
    d = build_boundary_diagnostic(c, 'left')
    assert d.peak is None and not d.eligible.any()
    assert 'at least two' in d.peak_status
    assert d.source_positions[0] == -9.
    assert d.source_positions[-1] == 69.
    assert d.positions[0] == .5


def test_diagnostics_on_actual_collective_search_without_additional_prediction():
    from grid_geometry.recognition.boundary_planning import BoundaryTilePlan
    from grid_geometry.recognition.boundary_search import search_boundaries
    from grid_geometry.recognition.phase_evidence import compact_oracle
    image = Image.new('RGB', (200, 200))
    plan = BoundaryTilePlan(prepare_observations(image, (60,60,100,100), tile_size=(40,40)), (('left',),))
    calls = []
    def predict(canvas):
        calls.append(canvas.shape)
        fields = np.zeros((9,40,40), np.float32)
        fields[5,5:35,1 if len(calls) == 1 else 29] = .9
        return fields
    boundary = search_boundaries(image, plan, compact_oracle(predict), scale=1.)
    result, _, _ = example()
    old = result.grids[0].compact_result
    validation = validate_boundary_geometry(reconstruct_boundary_consensus(boundary, SourceLattice(0,0,20,20)))
    result.grids[0].compact_result = replace(old, plan=plan, boundary_search=boundary, validation=validation)
    state = RecognitionSelection(); state.replace(result)
    c = boundary_context(state.snapshot, nodes(state.snapshot)['observations'].id)
    first = build_boundary_diagnostic(c, 'left', chain_index=0, attempt_index=0)
    final = build_boundary_diagnostic(c, 'left', chain_index=0, attempt_index=1)
    assert first.attempt.movement == first.attempt.group_movement == 'left'
    assert first.vote is None
    assert final.chain.recovered and final.attempt.movement is None
    assert final.peak_source == first.peak_source == pytest.approx(61.5)
    assert final.vote.snapped.lattice_coordinate == 60
    assert source_overlay(c, final).boxes[-1] == ((32.,60.,72.,100.), True)
    assert len(calls) == 2
