"""Initial boundary-aware planning and preferred scale selection."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from grid_geometry.recognition import adaptive_search
from grid_geometry.recognition.boundary_planning import (
    prepare_boundary_observations,
    search_boundary_lattice,
)
from grid_geometry.recognition.observation_planning import known_rectangle
from grid_geometry.recognition.lattice_consensus import periodic_distance


@pytest.mark.parametrize(
    "scale, box, expected_crop",
    [
        (1.0, (200, 200, 1100, 1100), (142, 142, 1158, 1158)),
        (0.5, (400, 400, 2200, 2200), (284, 284, 2316, 2316)),
    ],
)
def test_margin_even_spacing_and_expected_sides(scale, box, expected_crop):
    image = Image.new("RGB", (2600, 2600), "white")
    result = prepare_boundary_observations(image, box, scale=scale)
    plan = result.prepared
    assert plan.requested_box == expected_crop
    assert plan.layout == (3, 3)
    assert plan.transform.resized_size == (1016, 1016)
    assert [tile.box[0] for tile in plan.tiles[:3]] == [0, 316, 632]
    assert [tile.box[1] for tile in plan.tiles[::3]] == [0, 316, 632]
    assert all(tile.image.size == (384, 384) for tile in plan.tiles)
    assert all(tile.known_mask.all() for tile in plan.tiles)
    assert result.expected_sides == (
        ("left", "top"), ("top",), ("right", "top"),
        ("left",), (), ("right",),
        ("left", "bottom"), ("bottom",), ("right", "bottom"),
    )
    first, last = plan.tiles[0], plan.tiles[-1]
    np.testing.assert_allclose(first.screen_to_input(box[:2]), (58, 58))
    np.testing.assert_allclose(last.screen_to_input(box[2:]), (326, 326))
    np.testing.assert_allclose(last.input_to_screen((326, 326)), box[2:])


def test_small_board_centered_in_real_context():
    image = Image.new("RGB", (600, 600), "white")
    result = prepare_boundary_observations(image, (250, 270, 350, 330))
    assert result.prepared.requested_box == (108, 108, 492, 492)
    assert result.prepared.layout == (1, 1)
    assert result.expected_sides == (("left", "right", "top", "bottom"),)
    tile = result.prepared.tiles[0]
    np.testing.assert_allclose(tile.screen_to_input((300, 300)), (192, 192))
    assert tile.known_mask.all()
    assert np.asarray(tile.image).min() == 255


def test_single_tile_axis_and_unknown_exterior():
    image = Image.new("RGB", (200, 1200), "white")
    result = prepare_boundary_observations(image, (0, 200, 100, 1100))
    assert result.prepared.layout == (1, 3)
    assert result.expected_sides == (
        ("left", "right", "top"),
        ("left", "right"),
        ("left", "right", "bottom"),
    )
    tile = result.prepared.tiles[0]
    assert result.prepared.requested_box == (-142, 142, 242, 1158)
    assert known_rectangle(tile.known_mask) == (142, 0, 342, 384)
    assert not tile.known_mask[:, :142].any()
    assert not tile.known_mask[:, 342:].any()
    assert tile.known_mask[:, 142:342].all()


@pytest.mark.parametrize(
    "box, scale",
    [
        ((0, 0, 0, 100), 1.0),
        ((0, 0, 100, 100), 0.0),
        ((0, 0, 100, 100), 1.1),
        ((0, 0, 100, 100), float("nan")),
    ],
)
def test_invalid_planning_inputs(box, scale):
    with pytest.raises(ValueError):
        prepare_boundary_observations(Image.new("RGB", (100, 100)), box, scale=scale)


def _search(monkeypatch, estimates, *, preferred=True):
    calls = []

    def predict(canvas):
        calls.append(canvas.shape)
        return np.zeros((9, *canvas.shape[:2]), dtype=np.float32)

    def handoff(tile, fields, **kwargs):
        estimate = estimates[len(calls) - 1]
        hypothesis = None
        if estimate is not None:
            hypothesis = SimpleNamespace(
                x=SimpleNamespace(origin=3.25, pitch=estimate[0]),
                y=SimpleNamespace(origin=4.75, pitch=estimate[1]),
            )
        return SimpleNamespace(
            known_box=known_rectangle(tile.known_mask),
            hypothesis=hypothesis,
            local_valid=hypothesis is not None,
        )

    def phase_handoff(tile, fields, **kwargs):
        estimate = estimates[len(calls) - 1]
        lattice = None
        if estimate is not None:
            pitch = tile.pitch_to_screen(estimate)
            origin = tile.input_to_screen((3.25, 4.75))
            lattice = adaptive_search.SourceLattice(*origin, *pitch)
        return adaptive_search.PreliminaryPhaseObservation(
            lattice, known_rectangle(tile.known_mask), None, fields, None,
        )

    monkeypatch.setattr(adaptive_search, "observation_from_prepared", handoff)
    monkeypatch.setattr(adaptive_search, "_phase_observation", phase_handoff)
    search = search_boundary_lattice if preferred else adaptive_search.search_lattice
    result = search(
        Image.new("RGB", (1600, 1600)),
        (100, 100, 1500, 1500),
        0,
        predict,
        adaptive_search.SearchSettings(max_trials=len(estimates)),
    )
    return result, calls


@pytest.mark.parametrize(
    "estimates, selected",
    [
        ([(12.0, 13.0), (6.0, 6.5)], 0),
        ([(32.0, 31.0), (16.0, 15.5)], 0),
        ([(48.0, 50.0), (24.0, 25.0)], 1),
        ([(32.3, 32.1), (15.9, 15.8)], 1),
        ([None, (48.0, 49.0), (24.0, 24.5)], 2),
        ([(48.0, 50.0), None], 0),
        ([(56.0, 58.0), (36.0, 34.0), None], 1),
    ],
)
def test_preferred_scale_and_fallback(monkeypatch, estimates, selected):
    result, calls = _search(monkeypatch, estimates)
    assert result.termination == "accepted"
    assert result.selected_scale == 0.5 ** selected
    assert result.selected_trial is result.trials[selected]
    assert result.selected_trial_index == selected
    expected = estimates[selected]
    assert result.selected_trial.candidate_pitch == pytest.approx(expected)
    assert (result.lattice.pitch_x, result.lattice.pitch_y) == pytest.approx(
        result.selected_trial.source_pitch,
    )
    if max(expected) <= 32.0:
        assert len(calls) == selected + 1
    else:
        assert len(calls) == len(estimates)


def test_legacy_search_still_stops_at_first_valid_trial(monkeypatch):
    result, calls = _search(monkeypatch, [(48.0, 50.0), (24.0, 25.0)], preferred=False)
    assert result.selected_scale == 1.0
    assert len(calls) == 1


def test_no_valid_scale(monkeypatch):
    result, calls = _search(monkeypatch, [None, None])
    assert result.termination == "trial_limit"
    assert result.selected_trial is None
    assert result.lattice is None
    assert len(calls) == 2


def test_phase_only_search_uses_actual_scale_and_ignores_local_extent(monkeypatch):
    # Odd requested dimensions yield distinct actual scales, not nominal .5.
    # A missing occupancy row band interrupts the local rectangle without
    # destroying its periodic phase evidence.
    box = (-12, -8, 193, 199)
    scale = (102 / 205, 104 / 207)
    pitch = (25., 26.)
    origin = (3.2, 5.6)
    settings = adaptive_search.SearchSettings(input_size=(144, 144), initial_scale=.5, max_trials=1)

    def predict(canvas):
        y, x = np.indices(canvas.shape[:2], dtype=np.float32)
        x = 2 * np.pi * (box[0] + (x + .5) / scale[0] - origin[0]) / pitch[0]
        y = 2 * np.pi * (box[1] + (y + .5) / scale[1] - origin[1]) / pitch[1]
        fields = np.zeros((9, *canvas.shape[:2]), dtype=np.float32)
        fields[:4] = np.stack((np.cos(x), np.sin(x), np.cos(y), np.sin(y)))
        fields[4] = 1
        fields[4, 40:60] = 0
        return fields, canvas.copy()

    def unexpected(*args, **kwargs):
        pytest.fail("preliminary search must not decode or validate a local rectangle")

    monkeypatch.setattr(adaptive_search, "observation_from_prepared", unexpected)
    result = search_boundary_lattice(Image.new("RGB", (200, 200)), box, 0, predict, settings)
    assert result.termination == "accepted"
    trial = result.selected_trial
    assert trial.actual_scale == pytest.approx(scale)
    assert trial.source_pitch == pytest.approx(pitch, abs=.08)
    assert trial.candidate_pitch == pytest.approx(np.multiply(pitch, scale), abs=.04)
    assert trial.known_box == known_rectangle(trial.prepared.known_mask)
    assert trial.decoder_status == "fitted"
    assert periodic_distance(result.lattice.origin_x, origin[0], pitch[0]) < .5
    assert periodic_distance(result.lattice.origin_y, origin[1], pitch[1]) < .5
    observation = trial.observation
    assert observation.full_fields.shape == (9, 144, 144)
    np.testing.assert_array_equal(observation.input_array, np.asarray(trial.prepared.image))
    x0, y0, x1, y1 = trial.known_box
    assert not observation.phase.x_support[:x0].any()
    assert not observation.phase.x_support[x1:].any()
    assert not observation.phase.y_support[:y0].any()
    assert not observation.phase.y_support[y1:].any()
    assert not observation.phase.y_support[40:60].any()


@pytest.mark.parametrize("box, reason", [
    ((0, 0, 100, 100), "insufficient_or_ambiguous_phase_evidence"),
    ((120, 120, 220, 220), "empty known rectangle"),
])
def test_phase_only_search_rejects_missing_evidence(box, reason):
    result = search_boundary_lattice(
        Image.new("RGB", (100, 100)), box, 0,
        lambda canvas: np.zeros((9, *canvas.shape[:2]), dtype=np.float32),
        adaptive_search.SearchSettings(max_trials=1),
    )
    assert result.termination == "trial_limit"
    assert result.selected_trial is None and result.lattice is None
    assert result.trials[0].reasons == (reason,)
    assert result.trials[0].candidate_pitch is None
    assert result.trials[0].source_pitch is None
    assert not result.trials[0].local_accepted
    assert result.trials[0].decoder_status == "unresolved"
