"""Compose the real boundary-first stages with deterministic target fields."""
from contextlib import contextmanager

import numpy as np
from PIL import Image
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition import boundary_recognition
from grid_geometry.recognition.adaptive_search import SearchSettings
from grid_geometry.recognition.boundary_recognition import recognize_boundary_adaptive
from grid_geometry.recognition.phase_evidence import compact_from_fields, compact_oracle


def _image():
    # Encode source coordinates so the oracle can derive each crop transform
    # from RGB alone. Blue distinguishes real pixels from off-source padding.
    y, x = np.indices((256, 256), dtype=np.uint8)
    return Image.fromarray(np.stack((x, y, np.full_like(x, 255)), axis=-1))


def _oracle(geometry, *, omit_boundaries=False):
    calls = []

    def predict(canvas):
        calls.append(canvas.copy())
        known = canvas[:, :, 2] == 255
        ys, xs = np.nonzero(known)
        if not len(xs):
            return np.zeros((9, *known.shape), dtype=np.float32)
        x, y = int(xs[0]), int(ys[0])
        left = int(canvas[y, x, 0]) - x
        top = int(canvas[y, x, 1]) - y
        local = geometry.transformed(1, 1, -left, -top)
        fields, phase_mask, _ = phase_targets(
            (canvas.shape[1], canvas.shape[0]), local, known_mask=known,
        )
        fields[:4, ~phase_mask] = 0
        if omit_boundaries:
            fields[5:] = 0
        return fields

    return predict, calls


SETTINGS = SearchSettings(input_size=(144, 144), max_trials=1)


@pytest.mark.parametrize("reuse", [True, False])
def test_single_tile_full_pipeline_and_preliminary_reuse(reuse):
    box = (80, 80, 176, 176)
    geometry = PhaseGeometry(80, 80, 12, 12, box)
    predict, calls = _oracle(geometry)
    result = recognize_boundary_adaptive(
        _image(), box, 24, compact_oracle(predict),
        search_settings=SETTINGS, reuse_preliminary=reuse,
    )
    assert result.accepted, result.reasons
    assert result.plan.prepared.layout == (1, 1)
    assert result.selected_scale == 1.0
    assert result.accepted_geometry is result.candidate_geometry
    assert (result.candidate_geometry.columns, result.candidate_geometry.rows) == (8, 8)
    assert result.physical_box == pytest.approx(box, abs=0.1)
    assert result.candidate_geometry.x_edges[[0, -1]] == pytest.approx((80, 176), abs=0.5)
    assert result.candidate_geometry.y_edges[[0, -1]] == pytest.approx((80, 176), abs=0.5)
    assert result.validation.consensus.total_disagreement == 0
    assert result.final_lattice.pitch_x == pytest.approx(12, abs=0.1)
    assert result.final_lattice.pitch_y == pytest.approx(12, abs=0.1)
    assert result.reused_predictions == int(reuse)
    assert result.final_model_calls == int(not reuse)
    assert result.total_model_calls == len(calls) == 1 + int(not reuse)
    assert result.lattice_evidence.global_phase.method == "global"
    if reuse:
        assert result.boundary_search.observations[0].compact_prediction is result.search.selected_trial.observation.compact_prediction


def test_multitile_outward_search_accepts_without_corner_coverage():
    box = (32, 40, 224, 208)
    geometry = PhaseGeometry(32, 40, 12, 12, box)
    predict, calls = _oracle(geometry)
    # The initial margin cannot reach the true top or left boundary.
    # Side-group searches leave a corner hole, which no longer needs repair.
    result = recognize_boundary_adaptive(
        _image(), (68, 76, 224, 208), 0, compact_oracle(predict),
        search_settings=SETTINGS,
    )
    assert result.accepted, result.reasons
    assert result.plan.prepared.layout == (2, 2)
    assert result.physical_box == pytest.approx(box, abs=0.1)
    assert (result.candidate_geometry.columns, result.candidate_geometry.rows) == (16, 14)
    assert result.validation.consensus.total_disagreement == 0
    assert result.accepted_geometry is result.candidate_geometry
    assert len(result.boundary_search.observations) == len(result.lattice_evidence.observations)
    # A pixel inside the recovered top-left corner is genuinely unobserved.
    for observation in result.boundary_search.observations:
        tile = observation.prepared
        x, y = np.floor(tile.screen_to_input((33.5, 41.5))).astype(int)
        h, w = tile.known_mask.shape
        assert not (0 <= x < w and 0 <= y < h and tile.known_mask[y, x])
    assert len(result.boundary_search.chains) == 8
    assert result.total_model_calls == len(calls)
    assert any(len(chain.attempts) > 1 for chain in result.boundary_search.chains)


@pytest.mark.parametrize("policy", ["full_tiles", "sparse_tiles"])
def test_unresolved_preliminary_does_not_plan_final_tiles(monkeypatch, policy):
    def unexpected(*args, **kwargs):
        pytest.fail("final planning must not run after failed preliminary search")

    monkeypatch.setattr(boundary_recognition, "prepare_boundary_observations", unexpected)
    result = recognize_boundary_adaptive(
        _image(), (80, 80, 176, 176), 0,
        compact_oracle(lambda canvas: np.zeros((9, *canvas.shape[:2]), dtype=np.float32)),
        search_settings=SETTINGS, inference_policy=policy,
    )
    assert result.status == "search_unresolved"
    assert result.inference_policy == policy
    assert result.plan is None
    assert result.accepted_geometry is None
    assert result.total_model_calls == 1


def test_missing_final_lattice_does_not_fall_back_to_preliminary():
    box = (80, 80, 176, 176)
    oracle, calls = _oracle(PhaseGeometry(80, 80, 12, 12, box))
    count = 0

    def predict(canvas):
        nonlocal count
        count += 1
        if count == 1:
            return oracle(canvas)
        return np.zeros((9, *canvas.shape[:2]), dtype=np.float32)

    result = recognize_boundary_adaptive(
        _image(), box, 24, compact_oracle(predict), search_settings=SETTINGS, reuse_preliminary=False,
    )
    assert result.search.lattice is not None
    assert result.status == "no_final_lattice"
    assert result.final_lattice is None
    assert result.reasons == ("missing_lattice",)
    assert result.accepted_geometry is None
    assert result.total_model_calls == count


def test_missing_boundary_is_not_invented_from_occupancy():
    box = (80, 80, 176, 176)
    predict, calls = _oracle(PhaseGeometry(80, 80, 12, 12, box), omit_boundaries=True)
    result = recognize_boundary_adaptive(
        _image(), box, 24, compact_oracle(predict), search_settings=SETTINGS,
    )
    assert result.status == "rejected"
    assert result.final_lattice is not None
    assert result.candidate_geometry is None
    assert result.accepted_geometry is None
    assert "missing_left_boundary" in result.reasons
    assert result.total_model_calls == len(calls)


def test_batch_integration_preserves_geometry_and_image_count():
    box = (32, 32, 224, 212)
    geometry = PhaseGeometry(32, 32, 12, 12, box)
    sequential, _ = _oracle(geometry)
    expected = recognize_boundary_adaptive(_image(), box, 0, compact_oracle(sequential), search_settings=SETTINGS)
    predict, calls = _oracle(geometry)
    batches = []

    def predict_batch(canvases, masks):
        batches.append(len(canvases))
        return [compact_from_fields(predict(canvas), mask) for canvas, mask in zip(canvases, masks)]

    events = []

    @contextmanager
    def trace(name, **metadata):
        events.append(('start', name))
        try:
            yield
        finally:
            events.append(('end', name))

    actual = recognize_boundary_adaptive(_image(), box, 0, predict_batch, search_settings=SETTINGS, trace=trace)
    assert events == [
        ('start', 'Preliminary search'), ('end', 'Preliminary search'),
        ('start', 'Initial preparation'), ('end', 'Initial preparation'),
        ('start', 'Final inference and boundary search'), ('end', 'Final inference and boundary search'),
        ('start', 'Global decoding'), ('start', 'Global lattice'), ('end', 'Global lattice'),
        ('start', 'Boundary consensus and candidate geometry'), ('end', 'Boundary consensus and candidate geometry'),
        ('start', 'Rectangle validation'), ('end', 'Rectangle validation'), ('end', 'Global decoding'),
    ]
    assert batches[0] == 1 and batches[1] > 1
    assert expected.accepted and actual.accepted
    assert actual.total_model_calls == expected.total_model_calls == len(calls)
    assert actual.physical_box == pytest.approx(expected.physical_box)
    np.testing.assert_allclose(actual.accepted_geometry.x_edges, expected.accepted_geometry.x_edges)
    np.testing.assert_allclose(actual.accepted_geometry.y_edges, expected.accepted_geometry.y_edges)
    timings = actual.decoding_timings_ms
    assert actual.global_ms == pytest.approx(sum(timings[key] for key in (
        "lattice", "boundary_consensus", "rectangle_validation",
    )))


def test_compact_predictor_drives_search_without_dense_decoding_or_fusion():
    box = (32, 40, 224, 208)
    oracle, calls = _oracle(PhaseGeometry(32, 40, 12, 12, box))
    batches = []

    class Predictor:
        def __call__(self, canvases, known_masks):
            batches.append(len(canvases))
            outputs = []
            for canvas, mask in zip(canvases, known_masks):
                np.testing.assert_array_equal(mask, canvas[:, :, 2] == 255)
                outputs.append(compact_from_fields(oracle(canvas), mask))
            return outputs

    result = recognize_boundary_adaptive(
        _image(), (68, 76, 224, 208), 0, Predictor(),
        search_settings=SETTINGS,
    )
    assert result.accepted, result.reasons
    assert result.lattice_evidence.global_phase.method == "global"
    assert result.physical_box == pytest.approx(box, abs=.1)
    assert (result.accepted_geometry.rows, result.accepted_geometry.columns) == (14, 16)
    assert result.total_model_calls == sum(batches) == len(calls)
    assert batches[0] == 1 and batches[1] > 1
    assert "occupancy_fusion" not in result.decoding_timings_ms
    assert len(result.lattice_evidence.global_phase.checks) == len(result.lattice_evidence.observations)
    assert all(observation.compact_prediction is not None for observation in result.boundary_search.observations if observation.predicted)
    assert {"signal_alignment", "global_fft", "global_coherence"} <= result.decoding_timings_ms.keys()


def test_identical_rgb_with_different_known_masks_does_not_reuse_compact_prediction():
    image = Image.new("RGB", (144, 144))
    fields = phase_targets((144, 144), PhaseGeometry(36, 36, 12, 12, (36, 36, 108, 108)))[0]
    masks = []

    class Predictor:
        def __call__(self, canvases, known_masks):
            assert all(not canvas.any() for canvas in canvases)
            masks.extend(mask.copy() for mask in known_masks)
            return [compact_from_fields(fields, mask) for mask in known_masks]

    result = recognize_boundary_adaptive(
        image, (0, 0, 96, 96), 0, Predictor(), search_settings=SETTINGS,
    )
    assert result.search.termination == "accepted"
    assert len(masks) >= 2
    assert not np.array_equal(masks[0], masks[1])
    assert result.reused_predictions == 0
    assert result.total_model_calls == len(masks)


@pytest.mark.parametrize("left, batches", [(20, [1, 4]), (44, [1, 4, 2])])
def test_sparse_reconstruction_reuse_and_collective_retry(left, batches):
    box = (20, 20, 236, 236)
    oracle, calls = _oracle(PhaseGeometry(20, 20, 12, 12, box))
    observed = []

    def predict(canvases, masks):
        observed.append(len(canvases))
        return compact_oracle(oracle)(canvases, masks)

    result = recognize_boundary_adaptive(
        _image(), (left, *box[1:]), 0, predict, inference_policy="sparse_tiles",
        search_settings=SearchSettings(input_size=(96, 96), max_trials=1),
    )
    assert result.accepted, result.reasons
    assert result.inference_policy == "sparse_tiles"
    assert result.physical_box == pytest.approx(box, abs=.1)
    assert (result.accepted_geometry.rows, result.accepted_geometry.columns) == (18, 18)
    search = result.boundary_search
    assert len(search.initial_indices) == 5 and len(search.chains) == 8
    assert all(chain.initial_index != 2 for chain in search.chains)
    center = search.observations[2]
    trial = result.search.selected_trial
    assert center.compact_prediction is trial.observation.compact_prediction
    assert center.prepared is result.plan.prepared.tiles[2] and center.prepared is not trial.prepared
    assert result.lattice_evidence.observations[2].projection is center.compact_prediction.phase
    assert result.reused_predictions == 1
    assert observed == batches
    assert result.total_model_calls == sum(observed) == len(calls)
    assert search.additional_model_calls == len(search.observations) - 5 == (2 if left == 44 else 0)
    if left == 44:
        chains = [chain for chain in search.chains if chain.side == "left"]
        assert len(chains) == 2
        assert all(c.recovered and c.attempts[0].group_movement == "left" for c in chains)


@pytest.mark.parametrize("missing", [True, False])
def test_sparse_missing_or_conflicting_votes_reject_without_full_retry(missing):
    box = (20, 20, 236, 236)
    oracle, calls = _oracle(PhaseGeometry(20, 20, 12, 12, box), omit_boundaries=missing)

    def predict(canvas):
        fields = oracle(canvas)
        if not missing and canvas[0, 0, 1] > 128:
            fields[5] = np.roll(fields[5], 12, axis=1)
        return fields

    result = recognize_boundary_adaptive(
        _image(), box, 0, compact_oracle(predict), inference_policy="sparse_tiles",
        search_settings=SearchSettings(input_size=(96, 96), max_trials=1),
    )
    assert result.status == "rejected" and result.candidate_geometry is None
    assert ("missing_left_boundary" if missing else "ambiguous_left_boundary") in result.reasons
    assert result.plan.prepared.reference_layout == (3, 3)
    assert len(result.plan.prepared.tiles) == 5
    assert result.total_model_calls == len(calls) == 5


@pytest.mark.parametrize("policy", ["Sparse tiles (5-point)", None, []])
def test_invalid_policy_fails_before_inference(policy):
    with pytest.raises(ValueError, match="inference policy"):
        recognize_boundary_adaptive(_image(), (0, 0, 256, 256), 0, pytest.fail, inference_policy=policy)
