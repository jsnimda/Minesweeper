"""Compose the real boundary-first stages with deterministic target fields."""
import numpy as np
from PIL import Image
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition import boundary_recognition
from grid_geometry.recognition.adaptive_search import SearchSettings
from grid_geometry.recognition.boundary_recognition import recognize_boundary_adaptive
from grid_geometry.recognition.boundary_search import (
    BoundarySearchObservation,
    BoundarySearchResult,
    extend_boundary_observations,
)
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.phase_evidence import compact_from_fields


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
        _image(), box, 24, predict,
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
    assert result.validation.occupancy is None
    assert result.final_lattice.pitch_x == pytest.approx(12, abs=0.1)
    assert result.final_lattice.pitch_y == pytest.approx(12, abs=0.1)
    assert result.reused_predictions == int(reuse)
    assert result.final_model_calls == int(not reuse)
    assert result.coverage_model_calls == 0
    assert result.total_model_calls == len(calls) == 1 + int(not reuse)
    assert result.lattice_evidence.global_phase.method == "global"
    assert result.search.selected_trial.observation.full_fields is None
    assert all(observation.full_fields is None for observation in result.boundary_search.observations)


def test_multitile_outward_search_accepts_without_corner_coverage():
    box = (32, 40, 224, 208)
    geometry = PhaseGeometry(32, 40, 12, 12, box)
    predict, calls = _oracle(geometry)
    # The initial margin cannot reach the true top or left boundary.
    # Side-group searches leave a corner hole, which no longer needs repair.
    result = recognize_boundary_adaptive(
        _image(), (68, 76, 224, 208), 0, predict,
        search_settings=SETTINGS,
    )
    assert result.accepted, result.reasons
    assert result.plan.prepared.layout == (2, 2)
    assert result.physical_box == pytest.approx(box, abs=0.1)
    assert (result.candidate_geometry.columns, result.candidate_geometry.rows) == (16, 14)
    assert result.validation.consensus.total_disagreement == 0
    assert result.validation.occupancy is None
    assert result.occupancy_evidence is None
    assert result.accepted_geometry is result.candidate_geometry
    assert result.coverage_model_calls == result.coverage_observation_count == 0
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


def test_unresolved_preliminary_does_not_plan_final_tiles(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("final planning must not run after failed preliminary search")

    monkeypatch.setattr(boundary_recognition, "prepare_boundary_observations", unexpected)
    result = recognize_boundary_adaptive(
        _image(), (80, 80, 176, 176), 0,
        lambda canvas: np.zeros((9, *canvas.shape[:2]), dtype=np.float32),
        search_settings=SETTINGS,
    )
    assert result.status == "search_unresolved"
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
        _image(), box, 24, predict, search_settings=SETTINGS, reuse_preliminary=False,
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
        _image(), box, 24, predict, search_settings=SETTINGS,
    )
    assert result.status == "rejected"
    assert result.final_lattice is not None
    assert result.candidate_geometry is None
    assert result.accepted_geometry is None
    assert "missing_left_boundary" in result.reasons
    assert result.total_model_calls == len(calls)


def test_coverage_extension_reuses_geometric_observations():
    image = _image()
    first = prepare_observations(image, (20, 20, 60, 60), tile_size=(40, 40)).tiles[0]
    extra = prepare_observations(image, (40, 40, 80, 80), tile_size=(40, 40)).tiles[0]
    empty = prepare_observations(image, (-80, -80, -40, -40), tile_size=(40, 40)).tiles[0]
    fields = np.zeros((9, 40, 40), dtype=np.float32)
    search = BoundarySearchResult((BoundarySearchObservation(first, fields),), (), (0,), 1, 0, 0)
    calls = []

    def predict(canvas):
        calls.append(canvas)
        return fields

    result = extend_boundary_observations(search, (first, extra, extra, empty), predict)
    assert len(calls) == 1
    assert len(result.observations) == 2
    assert result.initial_indices == search.initial_indices
    assert result.chains == search.chains
    assert result.model_calls == 2
    assert result.additional_model_calls == 1
    assert result.reused_observations == 2


def test_batch_integration_preserves_geometry_and_image_count():
    box = (32, 32, 224, 212)
    geometry = PhaseGeometry(32, 32, 12, 12, box)
    sequential, _ = _oracle(geometry)
    expected = recognize_boundary_adaptive(_image(), box, 0, sequential, search_settings=SETTINGS)
    predict, calls = _oracle(geometry)
    batches = []

    def predict_batch(canvases):
        batches.append(len(canvases))
        return [predict(canvas) for canvas in canvases]

    predict.predict_batch = predict_batch
    actual = recognize_boundary_adaptive(_image(), box, 0, predict, search_settings=SETTINGS)
    assert batches and batches[0] > 1
    assert expected.accepted and actual.accepted
    assert actual.total_model_calls == expected.total_model_calls == len(calls)
    assert actual.physical_box == pytest.approx(expected.physical_box)
    np.testing.assert_allclose(actual.accepted_geometry.x_edges, expected.accepted_geometry.x_edges)
    np.testing.assert_allclose(actual.accepted_geometry.y_edges, expected.accepted_geometry.y_edges)
    timings = actual.decoding_timings_ms
    assert actual.global_ms == pytest.approx(sum(timings[key] for key in (
        "lattice", "boundary_consensus", "rectangle_validation",
    )))


def test_compact_predictor_drives_search_without_dense_decoding_or_fusion(monkeypatch):
    from grid_geometry.recognition import boundary_evidence, boundary_search

    box = (32, 40, 224, 208)
    oracle, calls = _oracle(PhaseGeometry(32, 40, 12, 12, box))
    batches = []

    def unexpected(*args, **kwargs):
        pytest.fail("compact recognition must not request dense predictions or decode local rectangles")

    class Predictor:
        __call__ = unexpected
        predict_batch = unexpected
        predict_with_phase = unexpected

        def predict_batch_compact(self, canvases, known_masks):
            batches.append(len(canvases))
            outputs = []
            for canvas, mask in zip(canvases, known_masks):
                np.testing.assert_array_equal(mask, canvas[:, :, 2] == 255)
                outputs.append(compact_from_fields(oracle(canvas), mask))
            return outputs

    monkeypatch.setattr(boundary_evidence, "observation_from_prepared", unexpected)
    monkeypatch.setattr(boundary_evidence, "fuse_boundary_occupancy", unexpected)
    monkeypatch.setattr(boundary_search, "extend_boundary_observations", unexpected)
    monkeypatch.setattr(boundary_search, "extract_boundary_peak", unexpected)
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
    assert result.coverage_model_calls == result.coverage_observation_count == 0
    assert result.validation.occupancy is None
    assert result.occupancy_evidence is None
    assert "occupancy_fusion" not in result.decoding_timings_ms
    assert all(observation.occupancy is None for observation in result.boundary_search.observations)
    assert len(result.lattice_evidence.global_phase.checks) == len(result.lattice_evidence.observations)
    assert all(trial.observation.full_fields is None for trial in result.search.trials)
    assert all(observation.full_fields is None for observation in result.boundary_search.observations)
    assert all(observation.compact_prediction is not None for observation in result.boundary_search.observations if observation.predicted)
    assert {"signal_alignment", "global_fft", "global_coherence"} <= result.decoding_timings_ms.keys()


def test_identical_rgb_with_different_known_masks_does_not_reuse_compact_prediction():
    image = Image.new("RGB", (144, 144))
    fields = phase_targets((144, 144), PhaseGeometry(36, 36, 12, 12, (36, 36, 108, 108)))[0]
    masks = []

    class Predictor:
        def __call__(self, canvas):
            pytest.fail("must use compact prediction")

        def predict_batch_compact(self, canvases, known_masks):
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
