"""Boundary-aware global recognition on constructed lattice evidence."""
from dataclasses import replace

import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition.decoder import AxisExtent, FrequencyCandidate, GridHypothesis
from grid_geometry.recognition.global_geometry import BoundarySettings, GlobalSettings, RectangularSettings, recognize_global
from grid_geometry.recognition.tiles import TileObservation


def fixture(*, box=(33.25, 34.25, 79.25, 96.25), pitch=(12., 16.)):
    origin = (32., 32.)
    geometry = PhaseGeometry(*origin, *pitch, box)
    fields = phase_targets((144, 144), geometry)[0]
    x = AxisExtent(origin[0], pitch[0], 4, box[0], box[2], False, False)
    y = AxisExtent(origin[1], pitch[1], 4, box[1], box[3], False, False)
    h = GridHypothesis(x, y, FrequencyCandidate(pitch[0], origin[0] % pitch[0], 1., 1.),
                       FrequencyCandidate(pitch[1], origin[1] % pitch[1], 1., 1.), 1., 0., 1.)
    return [TileObservation((0, 0, 144, 144), h, True, fields=fields)], (144, 144)


def run(observations, shape, **kwargs):
    return recognize_global(observations, shape, GlobalSettings(strategy="boundary_aware", **kwargs))


def test_perfect_fractional_anisotropic_physical_edges():
    observations, shape = fixture()
    result = run(observations, shape)
    assert result.accepted, result.reasons
    assert (result.geometry.columns, result.geometry.rows) == (4, 4)
    assert result.geometry.x_edges[0] == pytest.approx(32.)
    assert result.geometry.y_edges[-1] == pytest.approx(96.)
    for side, expected in zip(("left", "top", "right", "bottom"), (33.25, 34.25, 79.25, 96.25)):
        evidence = result.boundaries[side]
        assert evidence["physical_position"] == pytest.approx(expected, abs=.6)
        assert evidence["confidence"] >= .5 and evidence["coverage"] == 1.
        assert abs(evidence["lattice_residual_cells"]) <= .35
    assert result.experimental["search_candidates"] <= 625
    assert result.experimental["duration_ms"] >= 0


@pytest.mark.parametrize("side", ["right", "bottom"])
def test_boundary_corrects_extra_occupancy_strip(side):
    observations, shape = fixture()
    fields = observations[0].fields.copy()
    if side == "right":
        fields[4, 32:96, 80:92] = .65
    else:
        fields[4, 96:112, 32:80] = .65
    observations[0] = replace(observations[0], fields=fields)
    result = run(observations, shape)
    assert result.geometry is not None
    assert (result.geometry.columns, result.geometry.rows) == (4, 4)
    assert result.experimental["selected_indices"] != result.experimental["initial_indices"]


def test_weak_missing_and_conflicting_boundaries_are_not_accepted():
    observations, shape = fixture()
    for channel in (5, 6, 7, 8):
        fields = observations[0].fields.copy()
        fields[channel] = 0
        result = run([replace(observations[0], fields=fields)], shape)
        assert not result.accepted and result.geometry is not None
        assert any("boundary" in reason for reason in result.reasons)
    fields = observations[0].fields.copy()
    fields[5] = 0
    fields[5, 34:96, 43:45] = 1
    result = run([replace(observations[0], fields=fields)], shape)
    assert not result.accepted or result.geometry.x_edges[0] != pytest.approx(32.)


def test_partial_unknown_and_negative_are_not_accepted():
    observations, shape = fixture()
    known = np.ones(shape, dtype=bool)
    known[:, :45] = False
    observation = replace(observations[0], local_valid=False, known_mask=known)
    result = run([observation], shape)
    assert not result.accepted
    assert not run([], shape).accepted
    fields = np.zeros((9, *shape), dtype=np.float32)
    negative = TileObservation((0, 0, 144, 144), None, False, fields=fields)
    assert not run([negative], shape).accepted


def test_zero_weight_and_tied_or_unknown_alternatives_do_not_silently_accept():
    observations, shape = fixture()
    fields = observations[0].fields.copy()
    fields[4] = .5
    fields[5:] = .5
    result = run([replace(observations[0], fields=fields)], shape,
                 boundary=BoundarySettings(boundary_weight=0.))
    assert not result.accepted
    assert result.geometry is not None
    assert any("ambiguous" in reason or "unobservable" in reason for reason in result.reasons)


def test_bounded_work_and_default_reference_strategies():
    observations, shape = fixture()
    default = recognize_global(observations, shape)
    reference = recognize_global(observations, shape, GlobalSettings(strategy="d7.5"))
    assert (default.accepted, default.reasons) == (reference.accepted, reference.reasons)
    d76 = recognize_global(observations, shape, GlobalSettings(strategy="d7.6"))
    assert d76.strategy == "d7.6"
    restricted = run(observations, shape, rectangular=RectangularSettings(max_search_work=1))
    assert not restricted.accepted and restricted.strategy == "boundary_aware"
    assert any("domain" in reason or "work" in reason or "rectangle" in reason for reason in restricted.reasons)


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True])
def test_invalid_boundary_settings(value):
    with pytest.raises(ValueError):
        BoundarySettings(boundary_weight=value)


@pytest.mark.parametrize("side", ["right", "bottom"])
def test_missing_occupancy_strip_retains_boundary_candidate_but_rejects_weak_interior(side):
    observations, shape = fixture()
    fields = observations[0].fields.copy()
    if side == "right":
        fields[4, 32:96, 68:80] = .49
    else:
        fields[4, 80:96, 32:80] = .49
    result = run([replace(observations[0], fields=fields)], shape)
    assert result.geometry is not None
    assert result.experimental["search_candidates"] <= 625
    assert result.geometry.columns <= 6 and result.geometry.rows <= 6
    if (result.geometry.columns, result.geometry.rows) == (4, 4):
        assert not result.accepted
        assert "insufficient interior board evidence" in result.reasons


def test_internal_false_peak_and_discontinuous_boundary_are_rejected():
    observations, shape = fixture()
    fields = observations[0].fields.copy()
    fields[5, 32:64, :] = 0
    fields[5, 32:64, 43:45] = 1
    result = run([replace(observations[0], fields=fields)], shape)
    assert not result.accepted
    assert result.geometry is not None
    assert any("boundary" in reason or "ambiguous" in reason for reason in result.reasons)


def test_partial_known_tile_preserves_candidate_and_reports_incomplete():
    observations, shape = fixture()
    source = observations[0]
    old = source.hypothesis
    x = replace(old.x, origin=old.x.origin - 45,
                visible_start=None, start_censored=True,
                visible_end=old.x.visible_end - 45)
    evidence = replace(old.x_evidence, origin_mod_pitch=x.origin % x.pitch)
    hypothesis = replace(old, x=x, x_evidence=evidence)
    partial = TileObservation((45, 0, 144, 144), hypothesis, True, fields=source.fields[:, :, 45:].copy())
    result = run([partial], shape)
    assert not result.accepted
    assert result.incomplete or any("unobservable" in reason for reason in result.reasons)
    assert np.isnan(result.boundary_probabilities[:, :, :45]).all()


def test_perfect_fields_traverse_local_and_boundary_global_decoding():
    from PIL import Image
    from grid_geometry.recognition.observation_planning import observation_from_prepared, prepare_observations

    geometry = PhaseGeometry(36., 36., 12., 12., (36., 36., 108., 108.))
    fields = phase_targets((144, 144), geometry)[0]
    tile = prepare_observations(Image.new("RGB", (144, 144)), (0, 0, 144, 144),
                                tile_size=(144, 144)).tiles[0]
    observation = observation_from_prepared(tile, fields)
    assert observation.local_valid
    result = run([observation], (144, 144))
    assert result.accepted, result.reasons
    assert (result.geometry.rows, result.geometry.columns) == (6, 6)
    np.testing.assert_allclose(result.geometry.x_edges[[0, -1]], [36., 108.], atol=1.)
    np.testing.assert_allclose(result.geometry.y_edges[[0, -1]], [36., 108.], atol=1.)
    assert result.boundary_probabilities.shape == (4, 144, 144)


def test_partial_alternative_coverage_cannot_establish_margin():
    observations, shape = fixture()
    source = observations[0]
    known = np.ones(shape, dtype=bool)
    known[:, 20:25] = False
    lattice_vote = replace(source, fields=None)
    evidence = TileObservation(source.box, None, False, fields=source.fields, known_mask=known)
    result = run([lattice_vote, evidence], shape)
    assert not result.accepted
    if result.geometry is not None:
        assert result.incomplete
        assert any("unobservable" in reason or "coverage" in reason for reason in result.reasons)
