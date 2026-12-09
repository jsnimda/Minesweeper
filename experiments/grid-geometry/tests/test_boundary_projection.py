"""Compact directional evidence preserves dense peak extraction semantics."""
import numpy as np
import pytest
import torch

from grid_geometry.recognition.boundary_projection import boundary_projections_to_cpu, project_boundary_batch
from grid_geometry.recognition.boundary_snap import extract_boundary_peak, extract_projected_boundary_peak
from grid_geometry.recognition.phase_evidence import validate_compact_prediction


SIDES = ("left", "right", "top", "bottom")


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_projected_vectors_match_masked_dense_reductions(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    rng = np.random.default_rng(42)
    fields = rng.uniform(0, 1, (3, 9, 19, 31)).astype(np.float32)
    masks = rng.random((3, 19, 31)) > 0.2
    masks[1] = False
    masks[2, :, :5] = False
    x, y = project_boundary_batch(torch.from_numpy(fields).to(device), torch.from_numpy(masks).to(device))
    assert x.shape == (3, 2, 3, 31) and y.shape == (3, 2, 3, 19)
    assert x.device.type == y.device.type == device
    assert x.dtype == y.dtype == (torch.float32 if device == "mps" else torch.float64)
    for index, packed in enumerate(boundary_projections_to_cpu(x, y)):
        for channel, side, projection in zip(range(5, 9), SIDES, packed):
            values, known = fields[index, channel], masks[index]
            axis = 0 if side in ("left", "right") else 1
            np.testing.assert_allclose(projection[0], np.where(known, values, 0).sum(axis=axis, dtype=np.float64), atol=2e-5, rtol=0)
            np.testing.assert_array_equal(projection[1], known.sum(axis=axis))
            np.testing.assert_array_equal(projection[2], (known & (values >= 0.5)).sum(axis=axis))
            expected = extract_boundary_peak(values, side, known_mask=known)
            actual = extract_projected_boundary_peak(projection, side, known_mask=known)
            if expected is None:
                assert actual is None
            else:
                assert actual.side == expected.side
                assert actual.physical_position == pytest.approx(expected.physical_position, abs=1e-5)
                assert actual.response == pytest.approx(expected.response, abs=2e-5)
                assert actual.observed_pixels == expected.observed_pixels
                assert actual.supporting_pixels == expected.supporting_pixels


@pytest.mark.parametrize("side", SIDES)
@pytest.mark.parametrize("case", ["single", "adjacent_tie", "separate_tie", "unequal_masks", "edge", "weak", "threshold"])
def test_projected_peak_preserves_dense_selection(side, case):
    fields = np.zeros((9, 12, 20), dtype=np.float32)
    known = np.ones((12, 20), dtype=bool)
    channel = 5 + SIDES.index(side)
    values = fields[channel] if side in ("left", "right") else fields[channel].T
    mask = known if side in ("left", "right") else known.T
    values[:, 5] = 0.75
    if case == "single":
        values[:, 4] = 0.25
        values[:, 6] = 0.5
    elif case in ("adjacent_tie", "unequal_masks"):
        values[:, 6] = 0.75
        if case == "unequal_masks":
            mask[0, 5] = mask[1, 6] = False
    elif case == "separate_tie":
        values[:, 8] = 0.75
    elif case == "edge":
        values[:, 5] = 0
        values[:, 0] = 0.75
    elif case == "weak":
        values[:, 5] = 0.25
        values[0, 5] = 1
    elif case == "threshold":
        values[:, 5] = 0
        values[:2, 5] = 0.5
    # Test boundary projections independently of occupancy movement statistics,
    # which require the rectangular known masks used by prepared tiles.
    x, y = project_boundary_batch(torch.from_numpy(fields[None]), torch.from_numpy(known[None]))
    (boundaries,) = boundary_projections_to_cpu(x, y)
    expected = extract_boundary_peak(fields[channel], side, known_mask=known)
    actual = extract_projected_boundary_peak(boundaries[channel - 5], side, known_mask=known)
    assert actual == expected
    if case in ("separate_tie", "unequal_masks", "weak"):
        assert actual is None
    else:
        assert actual is not None


def test_projection_excludes_unknown_nonfinite_values():
    fields = torch.zeros((1, 9, 7, 13))
    masks = torch.ones((1, 7, 13), dtype=torch.bool)
    masks[:, :, :4] = False
    fields[:, 5:, :, :4] = float("nan")
    fields[:, 5:, :, 5] = 0.5
    x, y = project_boundary_batch(fields, masks)
    assert torch.isfinite(x).all() and torch.isfinite(y).all()
    assert not x[..., :4].any()
    assert torch.all(x[:, :, 2, 5] == 7)


def test_projection_rejects_invalid_shape_or_mask():
    fields = torch.zeros((1, 9, 7, 13))
    masks = torch.ones((1, 7, 13), dtype=torch.bool)
    with pytest.raises(ValueError, match="fields"):
        project_boundary_batch(fields[:, :5], masks)
    with pytest.raises(ValueError, match="known masks"):
        project_boundary_batch(fields, masks.float())
    with pytest.raises(ValueError, match="known masks"):
        project_boundary_batch(fields, masks[:, :, :-1])


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_model_predictor_projects_boundaries_on_device(device, monkeypatch):
    from grid_geometry.evaluation import global_evaluate

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")

    class Model(torch.nn.Module):
        def forward(self, tensor):
            return tensor[:, :1].expand(-1, 9, -1, -1)

    calls = []

    def project(fields, masks):
        calls.append(fields.device.type)
        return project_boundary_batch(fields, masks)

    monkeypatch.setattr(global_evaluate, "project_boundary_batch", project)
    predictor = global_evaluate.ModelPredictor(Model(), torch.device(device), batch_size=2)
    images = [np.zeros((16, 24, 3), dtype=np.uint8) for _ in range(3)]
    masks = [np.ones((16, 24), dtype=bool) for _ in images]
    masks[1][:, :4] = False
    outputs = predictor.predict_batch_compact(images, masks)
    assert calls == [device, device]
    assert predictor.calls == 3 and predictor.forward_passes == 2
    expected_bytes = 3 * (
        16 * 24 * 4
        + 3 * (16 + 24) * 4
        + 6 * (16 + 24) * (4 if device == "mps" else 8)
        + 5 * 4
    )
    assert predictor.prediction_payload_bytes == expected_bytes
    for output, mask in zip(outputs, masks):
        validate_compact_prediction(output, mask.shape)
        np.testing.assert_array_equal(output.occupancy, np.full(mask.shape, 0.5))
        np.testing.assert_array_equal(output.occupancy_statistics, np.full(5, 0.5))
        for side, projection in zip(SIDES, output.boundaries):
            axis = 0 if side in ("left", "right") else 1
            np.testing.assert_array_equal(projection[1], mask.sum(axis=axis))
            np.testing.assert_array_equal(projection[2], projection[1])
            np.testing.assert_array_equal(projection[0], projection[1] * 0.5)
