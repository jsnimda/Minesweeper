import numpy as np
import pytest
import torch

from grid_geometry.recognition.predictor import ModelPredictor
from grid_geometry.recognition.frequency import directional_signal
from grid_geometry.recognition.occupancy_evidence import occupancy_movement_statistics
from grid_geometry.recognition.boundary_snap import extract_boundary_peak, extract_projected_boundary_peak
from grid_geometry.recognition.phase_evidence import phase_projections_to_cpu, project_phase_batch


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_batch_projection_matches_legacy_known_crop(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    rng = np.random.default_rng(42)
    fields = rng.uniform(-1, 1, size=(3, 9, 19, 31)).astype(np.float32)
    fields[:, 4:] = (fields[:, 4:] + 1) / 2
    masks = np.zeros((3, 19, 31), dtype=bool)
    masks[0, 2:17, 4:29] = True
    masks[1] = True
    # The third tile is entirely unknown, even with confident predictions.
    x, y = project_phase_batch(torch.from_numpy(fields).to(device), torch.from_numpy(masks).to(device))
    assert x.shape == (3, 3, 31) and y.shape == (3, 3, 19)
    assert x.device.type == y.device.type == device
    actual = phase_projections_to_cpu(x, y)
    for index, (x0, y0, x1, y1) in enumerate(((4, 2, 29, 17), (0, 0, 31, 19))):
        crop = fields[index, :, y0:y1, x0:x1]
        for axis, lo, hi in (("x", x0, x1), ("y", y0, y1)):
            expected, support = directional_signal(crop, axis)
            signal = getattr(actual[index], axis)
            weight = getattr(actual[index], f"{axis}_support")
            np.testing.assert_allclose(signal[lo:hi], expected, rtol=2e-5, atol=2e-6)
            np.testing.assert_allclose(weight[lo:hi], support, rtol=2e-5, atol=2e-6)
            assert not signal[:lo].any() and not signal[hi:].any()
            assert not weight[:lo].any() and not weight[hi:].any()
    assert not actual[2].x.any() and not actual[2].y.any()
    assert not actual[2].x_support.any() and not actual[2].y_support.any()


def test_projection_preserves_phase_coordinates_and_occupancy_threshold():
    fields = torch.zeros((1, 9, 7, 13))
    phase = 2 * torch.pi * (torch.arange(13) + 0.5) / 8
    fields[0, 0] = phase.cos()
    fields[0, 1] = phase.sin()
    fields[0, 2] = 1
    fields[0, 4] = 0.49
    fields[0, 4, 2:5, 4:11] = 0.5
    masks = torch.ones((1, 7, 13), dtype=torch.bool)
    (projection,) = phase_projections_to_cpu(*project_phase_batch(fields, masks))
    np.testing.assert_allclose(projection.x[4:11], np.exp(1j * phase[4:11].numpy()), atol=1e-6)
    np.testing.assert_allclose(projection.x_support[4:11], 1.5, atol=1e-6)
    np.testing.assert_allclose(projection.y_support[2:5], 3.5, atol=1e-6)
    assert not projection.x[:4].any() and not projection.x[11:].any()
    assert not projection.y[:2].any() and not projection.y[5:].any()


def test_projection_rejects_invalid_mask_and_threshold():
    fields = torch.zeros((2, 9, 7, 13))
    masks = torch.ones((2, 7, 13), dtype=torch.bool)
    with pytest.raises(ValueError, match="known masks"):
        project_phase_batch(fields, masks.float())
    with pytest.raises(ValueError, match="known masks"):
        project_phase_batch(fields, masks[:, :, :-1])
    with pytest.raises(ValueError, match="threshold"):
        project_phase_batch(fields, masks, occupancy_threshold=float("nan"))


def test_compact_predictor_matches_dense_output_and_batch_order():
    class Model(torch.nn.Module):
        def forward(self, tensor):
            return tensor[:, :1].expand(-1, 9, -1, -1)

    images = [np.full((16, 24, 3), i * 50, dtype=np.uint8) for i in range(5)]
    masks = [np.ones((16, 24), dtype=bool) for _ in images]
    masks[3][:, :4] = False
    from grid_geometry.models.unet import phase_predictions

    tensor = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2).float().div_(255)
    with torch.inference_mode():
        dense = phase_predictions(Model()(tensor)).numpy()
    predictor = ModelPredictor(Model(), torch.device("cpu"), batch_size=2)
    compact = predictor(images, masks)
    assert len(compact) == 5
    assert predictor.calls == 5 and predictor.forward_passes == 3
    assert predictor.prediction_payload_bytes == 5 * (3 * (16 + 24) * 4 + 6 * (16 + 24) * 8 + 5 * 4)
    for index, result in enumerate(compact):
        assert set(vars(result)) == {"phase", "boundaries", "occupancy_statistics"}
        np.testing.assert_allclose(
            result.occupancy_statistics,
            occupancy_movement_statistics(dense[index][4], masks[index]),
            atol=1e-6,
        )
        for channel, side, packed in zip(range(5, 9), ("left", "right", "top", "bottom"), result.boundaries):
            assert extract_projected_boundary_peak(packed, side, known_mask=masks[index]) == extract_boundary_peak(
                dense[index][channel], side, known_mask=masks[index],
            )
        expected = dense[index].copy()
        expected[4, ~masks[index]] = 0
        for axis in ("x", "y"):
            signal, support = directional_signal(expected, axis)
            np.testing.assert_allclose(getattr(result.phase, axis), signal, atol=1e-6)
            np.testing.assert_allclose(getattr(result.phase, f"{axis}_support"), support, atol=1e-5)
    with pytest.raises(ValueError, match="one known mask"):
        predictor(images, masks[:-1])
    assert predictor([], []) == []
    assert predictor.calls == 5 and predictor.forward_passes == 3


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_preliminary_predictor_projects_on_device_and_retains_compact_evidence(device, monkeypatch):
    from grid_geometry.recognition import predictor as predictor_module
    from grid_geometry.recognition import phase_evidence
    from grid_geometry.recognition.adaptive_search import SearchSettings
    from grid_geometry.recognition.boundary_planning import search_boundary_lattice
    from PIL import Image

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")

    class Model(torch.nn.Module):
        def forward(self, tensor):
            y = (torch.arange(tensor.shape[2], device=tensor.device) + .5) * (2 * torch.pi / 12)
            x = (torch.arange(tensor.shape[3], device=tensor.device) + .5) * (2 * torch.pi / 12)
            result = tensor.new_full((tensor.shape[0], 9, *tensor.shape[2:]), -8.)
            result[:, 0] = x.cos() * .8
            result[:, 1] = x.sin() * .8
            result[:, 2] = y.cos()[:, None] * .8
            result[:, 3] = y.sin()[:, None] * .8
            result[:, 4] = 8
            return result

    projection_calls = []

    def project(fields, masks):
        projection_calls.append(fields.device.type)
        return project_phase_batch(fields, masks)

    def unexpected(*args, **kwargs):
        pytest.fail("must reuse the device projection, not project again on CPU")

    monkeypatch.setattr(predictor_module, "project_phase_batch", project)
    monkeypatch.setattr(phase_evidence, "project_phase_batch", unexpected)
    predictor = ModelPredictor(Model(), torch.device(device))
    result = search_boundary_lattice(
        Image.new("RGB", (128, 128)), (0, 0, 128, 128), 0, predictor,
        SearchSettings(input_size=(128, 128), max_trials=1),
    )
    assert result.termination == "accepted"
    assert result.selected_trial.source_pitch == pytest.approx((12, 12), abs=.05)
    assert predictor.calls == predictor.forward_passes == 1
    assert projection_calls == [device]
    observation = result.selected_trial.observation
    assert observation.compact_prediction.phase is observation.phase
    with pytest.raises(ValueError, match="boolean known mask"):
        predictor((np.zeros((128, 128, 3), dtype=np.uint8),), (np.zeros((128, 128)),))
    assert predictor.calls == 1
