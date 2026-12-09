"""Compact lattice aggregation, independent of dense geometry decoding."""
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from grid_geometry.recognition.global_phase import (
    PhaseObservation,
    combine_phase_signals,
    estimate_global_phase_lattice,
    estimate_local_phase_lattice,
)
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.phase_evidence import PhaseProjection
from grid_geometry.recognition.lattice_consensus import periodic_distance


def observation(offset=(0, 0), scale=(1, 1), size=(192, 192), pitch=(17.3, 19.7), origin=(3.2, 5.6), weight=1.):
    signals = []
    for axis, length in enumerate(size):
        positions = offset[axis] + (np.arange(length)+.5)/scale[axis]
        phase = np.exp(2j*np.pi*(positions-origin[axis])/pitch[axis])
        signals.extend((phase.astype(np.complex64), np.full(length, weight, dtype=np.float32)))
    return PhaseObservation(PhaseProjection(*signals), offset, scale)


def test_aligned_weighted_overlap_and_unknown_gap():
    a = observation(size=(8, 8))
    b = observation(offset=(4, 0), size=(8, 8), weight=3.)
    c = observation(offset=(16, 0), size=(8, 8))
    # Make the overlap genuinely different, so this checks weighted blending.
    b = replace(b, projection=replace(b.projection, x=-b.projection.x))
    x, y = combine_phase_signals((a, b, c))
    assert x.start == y.start == 0
    np.testing.assert_allclose(x.signal[:4], a.projection.x[:4])
    np.testing.assert_allclose(x.signal[4:8], (a.projection.x[4:]+3*b.projection.x[:4])/4, atol=1e-7)
    np.testing.assert_allclose(x.support, [1]*4+[4]*4+[3]*4+[0]*4+[1]*8)
    assert not x.signal[12:16].any()
    np.testing.assert_allclose(y.support, 5.)


def test_fractional_alignment_preserves_unknown_and_support_weighting():
    a = observation(size=(8, 8), weight=0.)
    b = observation(offset=(-2.25, 0), scale=(.8, 1), size=(8, 8))
    support = b.projection.x_support.copy()
    support[3:5] = 0
    b = replace(b, projection=replace(b.projection, x_support=support))
    x, _ = combine_phase_signals((a, b))
    positions = np.arange(x.start, x.start+len(x.signal))+.5
    local = (positions-b.source_offset[0])*b.scale[0]
    unknown = (local >= 3) & (local < 5)
    assert unknown.any()
    assert not x.support[unknown].any()
    assert not x.signal[unknown].any()
    index = np.flatnonzero((local > 1) & (local < 2))[0]
    expected = np.interp(local[index]-.5, np.arange(8), b.projection.x)
    assert x.signal[index] == pytest.approx(expected)


def test_prepared_transform_uses_tile_canvas_origin_not_crop_origin():
    prepared = prepare_observations(Image.new("RGB", (900, 500)), (-17, 9, 883, 509), scale=.5, tile_size=(192, 192))
    tile = prepared.tiles[-1]
    offset = tuple(tile.input_to_screen((0, 0)))
    scale = (tile.crop_transform.scale_x, tile.crop_transform.scale_y)
    p = observation(offset=offset, scale=scale, pitch=(34.6, 39.4)).projection
    actual = PhaseObservation.from_prepared(p, tile)
    assert actual.source_offset == offset
    assert actual.source_offset != tile.requested_box[:2]
    assert actual.scale == scale
    assert actual.projection is p


def test_global_lattice_two_axes_with_offsets_overlap_and_mixed_scale(monkeypatch):
    from grid_geometry.recognition import global_phase

    pitch = (34.6, 39.4)
    origin = (3.2, 5.6)
    observations = [
        observation(offset=(x, y), scale=scale, pitch=pitch, origin=origin)
        for x, y, scale in ((-15, 18, (.5, .5)), (330, 18, (.5, .5)), (660, 18, (.501, .498)), (330, 345, (.5, .5)))
    ]
    original = global_phase.frequency_candidates
    calls = []

    def count(signal, support, **kwargs):
        calls.append((len(signal), kwargs["refinement"]))
        return original(signal, support, **kwargs)

    monkeypatch.setattr(global_phase, "frequency_candidates", count)
    result = estimate_global_phase_lattice(observations)
    assert result.method == "global"
    assert len(calls) == 2
    assert all(length > 192 and mode == "interpolated" for length, mode in calls)
    assert result.lattice.inliers == (0, 1, 2, 3)
    for axis in ("x", "y"):
        i = "xy".index(axis)
        actual_pitch = getattr(result.lattice, f"pitch_{axis}")
        actual_origin = getattr(result.lattice, f"origin_{axis}")
        assert actual_pitch == pytest.approx(pitch[i], abs=.02)
        assert periodic_distance(actual_origin, origin[i], pitch[i]) < .5
    assert result.timings_ms.keys() >= {"signal_alignment", "global_fft", "global_coherence"}


def test_single_tile_compact_preliminary_lattice_ignores_missing_extent():
    obs = observation(offset=(-51, 37), scale=(.5, .5), pitch=(34.6, 39.4))
    support = obs.projection.x_support.copy()
    support[48:80] = 0
    obs = replace(obs, projection=replace(obs.projection, x_support=support))
    result = estimate_local_phase_lattice(obs)
    assert result.pitch_x == pytest.approx(34.6, abs=.04)
    assert result.pitch_y == pytest.approx(39.4, abs=.04)
    assert periodic_distance(result.origin_x, 3.2, 34.6) < .5
    assert periodic_distance(result.origin_y, 5.6, 39.4) < .5


def test_weak_and_empty_observations_do_not_vote():
    good = observation()
    weak = replace(good, projection=replace(good.projection, x=good.projection.x*.01, y=good.projection.y*.01))
    empty = observation(weight=0.)
    result = estimate_global_phase_lattice((empty, good, weak))
    assert result.lattice.inliers == (1,)
    assert result.lattice.rejected == (0, 2)
    assert result.checks[0] == result.checks[2] == (None, None)
    assert estimate_global_phase_lattice((empty,)).lattice is None
    assert estimate_global_phase_lattice(()).reasons == ("no_observations",)


def test_conflicting_phase_origins_are_not_averaged_into_accepted_lattice():
    a = observation()
    b = observation(origin=(3.2+17.3/2, 5.6+19.7/2))
    result = estimate_global_phase_lattice((a, b))
    assert result.method == "unresolved"
    assert result.lattice is None
    assert "missing_or_ambiguous_local_consensus" in result.reasons


def test_compact_local_fallback_recovers_dominant_agreeing_tiles():
    good = [observation(offset=(x, 0)) for x in (0, 160, 320)]
    # One contradictory tile dominates the combined spectrum by support,
    # but cannot dominate independent observation-level agreement.
    bad = observation(pitch=(10., 11.), weight=1000.)
    observations = (*good, bad)
    direct = estimate_global_phase_lattice(observations, fallback=False)
    assert direct.lattice is None
    result = estimate_global_phase_lattice(observations)
    assert result.method == "local_fallback"
    assert result.lattice.inliers == (0, 1, 2)
    assert result.lattice.rejected == (3,)
    assert result.lattice.pitch_x == pytest.approx(17.3, abs=.02)
    assert result.lattice.pitch_y == pytest.approx(19.7, abs=.02)
    assert "local_fallback" in result.timings_ms


def test_invalid_transform_and_support():
    obs = observation()
    with pytest.raises(ValueError, match="transform"):
        combine_phase_signals((replace(obs, scale=(1, 0)),))
    with pytest.raises(ValueError, match="support"):
        estimate_global_phase_lattice((replace(obs, projection=replace(obs.projection, x_support=-obs.projection.x_support)),))
    with pytest.raises(ValueError, match="agreement"):
        estimate_global_phase_lattice((obs,), min_inlier_fraction=.5)


def test_complementary_axes_and_sparse_evidence():
    a = observation()
    b = replace(a, projection=replace(a.projection, x_support=np.zeros_like(a.projection.x_support)))
    a = replace(a, projection=replace(a.projection, y_support=np.zeros_like(a.projection.y_support)))
    result = estimate_global_phase_lattice((a, b))
    assert result.method == "global"
    assert result.lattice.inliers == (0, 1)
    assert result.checks[0][1] is None and result.checks[1][0] is None
    assert estimate_global_phase_lattice((a,)).lattice is None
    sparse = observation(size=(8, 8))
    assert estimate_local_phase_lattice(sparse) is None
    assert estimate_global_phase_lattice((sparse,)).lattice is None
