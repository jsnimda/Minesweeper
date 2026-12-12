"""Phase diagnostics read retained evidence, including rejected and empty results."""
from dataclasses import replace

import numpy as np
import pytest

from grid_geometry.recognition.boundary_evidence import estimate_compact_boundary_lattice
from grid_geometry.recognition.frequency import frequency_candidates, _proposals
from grid_geometry.recognition.global_phase import PhaseObservation, estimate_local_phase_lattice
from grid_geometry.recognition.phase_evidence import CompactPrediction, PhaseProjection
from recognition_lab.inspection.phase_inspection import (axis_diagnostic, available_scopes, build_diagnostic,
                                               lattice_preview, observation_series, stored_frequency)
from recognition_lab.recognition.state import RecognitionSelection
from tests.support.observations import example, nodes


def fixture():
    result, trials, boundary = example()
    compact = result.grids[0].compact_result
    def prediction(tile):
        x, y = tile.input_to_screen((0, 0))
        sx, sy = tile.crop_transform.scale_x, tile.crop_transform.scale_y
        width, height = tile.image.size
        signal = lambda length, scale, offset: np.exp(2j*np.pi*(offset + (np.arange(length)+.5)/scale - 4)/24)
        p = PhaseProjection(signal(width, sx, x), tile.known_mask.sum(axis=0).astype(float),
                            signal(height, sy, y), tile.known_mask.sum(axis=1).astype(float))
        return CompactPrediction(p, tuple(np.zeros((3, n)) for n in (width,width,height,height)), np.zeros(5))
    trials = tuple(replace(t, observation=replace(t.observation, compact_prediction=prediction(t.prepared))) for t in trials)
    boundary = replace(boundary, observations=tuple(replace(o, compact_prediction=prediction(o.prepared)) if o.predicted else o
                                                    for o in boundary.observations))
    evidence = estimate_compact_boundary_lattice(boundary)
    result.grids[0].compact_result = replace(compact, search=replace(compact.search, trials=trials),
                                            boundary_search=boundary, lattice_evidence=evidence)
    selection = RecognitionSelection(); selection.replace(result)
    return selection, nodes(selection.snapshot), evidence


def test_exact_frequency_proposals_and_refinement():
    n = 384; x = np.arange(n)+.5
    signal = np.exp(2j*np.pi*(x-3.7)/19.37)
    support = np.ones(n); support[:20] = 0; support[80:110] = 0
    actual = axis_diagnostic(signal, support)
    expected = frequency_candidates(signal, support, refinement='interpolated')
    assert actual.candidates == tuple(expected)
    np.testing.assert_array_equal(actual.proposals, _proposals(signal, support, 6, 64, 4, interpolate=True)[0])
    np.testing.assert_array_equal(actual.positions, x)
    fft = np.fft.fftfreq(2048); valid = (fft >= 1/64) & (fft <= 1/6)
    np.testing.assert_array_equal(actual.frequencies, fft[valid])
    np.testing.assert_array_equal(actual.spectrum, np.abs(np.fft.fft(signal*support, n=2048))[valid])
    assert actual.eligible and actual.eligible[0].pitch == pytest.approx(19.37, abs=.02)
    assert actual.space == 'Model-input px'


@pytest.mark.parametrize('n', [0, 40])
def test_empty_support(n):
    d = axis_diagnostic(np.zeros(n, complex), np.zeros(n))
    assert not d.candidates and not d.eligible and not len(d.proposals)
    assert not np.any(d.spectrum)


@pytest.mark.parametrize('signal,support', [([np.nan], [1]), ([1], [-1]), ([1,2],[1])])
def test_invalid_phase_evidence(signal, support):
    with pytest.raises(ValueError, match='Invalid retained'):
        axis_diagnostic(signal, support)


def test_local_uses_retained_input_and_does_not_rewrite_original_fit():
    state, groups, _ = fixture(); snapshot = state.snapshot
    identity = groups['preliminary'].children[0].id
    trial = snapshot.resolve(identity); before = np.asarray(trial.prepared.image).copy()
    d = build_diagnostic(snapshot, identity, 'Local')
    assert d.tile is trial.prepared and d.stored_lattice is trial.observation.lattice
    assert d.diagnostic_pair is not None
    expected = estimate_local_phase_lattice(PhaseObservation.from_prepared(trial.observation.phase, trial.prepared))
    assert d.diagnostic_pair[0].pitch / d.axes[0].scale == pytest.approx(expected.pitch_x)
    assert stored_frequency(d, 0) == pytest.approx(1/16)  # stored fit intentionally differs
    np.testing.assert_array_equal(d.axes[0].signal, trial.observation.phase.x)
    np.testing.assert_array_equal(d.axes[0].support, trial.observation.phase.x_support)
    assert d.axes[0].source_positions()[0] == pytest.approx(-9.)
    preview = lattice_preview(d)
    assert preview is not trial.prepared.image and preview.size == trial.prepared.image.size
    assert np.any(np.asarray(preview) != before)
    np.testing.assert_array_equal(np.asarray(trial.prepared.image), before)


def test_global_retained_alignment_and_checks_with_per_observation_transforms():
    state, groups, evidence = fixture(); snapshot = state.snapshot
    identity = groups['observations'].id
    d = build_diagnostic(snapshot, identity, 'Global')
    phase = evidence.global_phase
    assert d.stored_lattice is phase.lattice and d.checks is phase.checks
    assert d.observations is evidence.observations and d.method == phase.method
    for axis, (diag, combined) in enumerate(zip(d.axes, phase.signals)):
        reference = evidence.observations[0]
        np.testing.assert_array_equal(diag.signal, combined.signal)
        np.testing.assert_array_equal(diag.support, combined.support)
        np.testing.assert_allclose(diag.positions, reference.source_offset[axis] +
                                  (combined.start + np.arange(len(combined.signal))+.5)/reference.scale[axis])
        x, signal, support = observation_series(d, 1, axis)
        obs = evidence.observations[1]
        assert x[0] == pytest.approx(obs.source_offset[axis] + .5/obs.scale[axis])
        assert signal is (obs.projection.x, obs.projection.y)[axis]
        assert support is (obs.projection.x_support, obs.projection.y_support)[axis]
    assert lattice_preview(d) is None


def test_unresolved_and_stale_selections():
    state, groups, evidence = fixture(); snapshot = state.snapshot
    empty = groups['observations'].children[2].id
    assert available_scopes(snapshot, empty) == ('Global',)
    with pytest.raises(ValueError, match='No retained'):
        build_diagnostic(snapshot, empty, 'Local')
    result = snapshot.result; compact = result.grids[0].compact_result
    failed = replace(evidence.global_phase, lattice=None, method='unresolved', reasons=('conflicting_phase_evidence',))
    result.grids[0].compact_result = replace(compact, lattice_evidence=replace(evidence, lattice=None, global_phase=failed))
    state.replace(result)
    assert not available_scopes(state.snapshot, empty)
    identity = nodes(state.snapshot)['observations'].id
    d = build_diagnostic(state.snapshot, identity, 'Global')
    assert d.stored_lattice is None and stored_frequency(d, 0) is None
    assert d.method == 'unresolved' and d.reasons == ('conflicting_phase_evidence',)
    assert d.diagnostic_pair is not None  # an FFT proposal does not establish acceptance


def test_global_half_pixel_mapping_negative_start():
    d = axis_diagnostic(np.ones(8, complex), np.ones(8), scale=.5, offset=-34., global_space=True)
    np.testing.assert_array_equal(d.positions, -34 + (np.arange(8)+.5)/.5)
    assert d.space == 'Screenshot px'
