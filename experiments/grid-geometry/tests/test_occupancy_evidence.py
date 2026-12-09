"""Device-side occupancy movement statistics, independent of final validation."""
from dataclasses import replace
import math

import numpy as np
import pytest
import torch
from PIL import Image

from grid_geometry.recognition.boundary_planning import BoundaryTilePlan
from grid_geometry.recognition.boundary_search import search_boundaries
from grid_geometry.recognition.observation_planning import prepare_observations
from grid_geometry.recognition.occupancy_evidence import project_occupancy_batch
from grid_geometry.recognition.phase_evidence import compact_from_fields, validate_compact_prediction


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_occupancy_projection_matches_known_crop_means(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable")
    rng = np.random.default_rng(42)
    fields = rng.random((5, 9, 19, 31), dtype=np.float32)
    masks = np.zeros((5, 19, 31), dtype=bool)
    boxes = ((4, 2, 29, 17), (0, 0, 31, 19), (8, 7, 9, 8), (3, 2, 23, 12))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        masks[i, y0:y1, x0:x1] = True
    # Padding deliberately contains high occupancy, and the last tile is empty.
    fields[:, 4][~masks] = 1
    actual = project_occupancy_batch(torch.from_numpy(fields).to(device), torch.from_numpy(masks).to(device))
    assert actual.device.type == device and actual.shape == (5, 5)
    assert actual.dtype == torch.float32
    actual = actual.cpu().numpy()
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        crop = fields[i, 4, y0:y1, x0:x1]
        w = math.ceil(.1 * crop.shape[1])
        h = math.ceil(.1 * crop.shape[0])
        expected = (crop.mean(), crop[:, :w].mean(), crop[:, -w:].mean(), crop[:h].mean(), crop[-h:].mean())
        np.testing.assert_allclose(actual[i], expected, rtol=2e-6, atol=2e-7)
    np.testing.assert_array_equal(actual[-1], np.zeros(5))


def test_occupancy_projection_rejects_invalid_inputs():
    fields = torch.zeros((2, 9, 8, 13))
    masks = torch.ones((2, 8, 13), dtype=torch.bool)
    with pytest.raises(ValueError, match="floating fields"):
        project_occupancy_batch(fields[:, :5], masks)
    with pytest.raises(ValueError, match="known masks"):
        project_occupancy_batch(fields, masks.float())
    with pytest.raises(ValueError, match="known masks"):
        project_occupancy_batch(fields, masks[:, :-1])


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("probability", [0.0, 0.5, 1.0])
def test_compact_search_preserves_dense_movement(side, probability, monkeypatch):
    from grid_geometry.recognition import boundary_search

    image = Image.new("RGB", (200, 200))
    plan = BoundaryTilePlan(prepare_observations(
        image, (60, 60, 100, 100), scale=1, tile_size=(40, 40), overlap=0,
    ), ((side,),))
    first = np.zeros((9, 40, 40), dtype=np.float32)
    first[4] = probability
    second = first.copy()
    channel = 5 + ("left", "right", "top", "bottom").index(side)
    if side in ("left", "right"):
        second[channel, 5:35, 20] = .9
    else:
        second[channel, 20, 5:35] = .9
    pending = iter((first, second))
    dense = search_boundaries(image, plan, lambda _: next(pending), scale=1)
    assert dense.chains[0].recovered and dense.additional_model_calls == 1

    def unexpected(*args, **kwargs):
        pytest.fail("compact search must use the supplied movement statistics")

    pending = iter((first, second))

    def predict_compact(canvases, masks):
        outputs = []
        for mask in masks:
            fields = next(pending)
            prediction = compact_from_fields(fields, mask)
            # Exercise the same projection used by the model-backed predictor.
            statistics = project_occupancy_batch(torch.from_numpy(fields[None]), torch.from_numpy(mask[None]))[0].numpy()
            outputs.append(replace(prediction, occupancy_statistics=statistics))
        return outputs

    monkeypatch.setattr(boundary_search, "occupancy_movement_statistics", unexpected)
    compact = search_boundaries(image, plan, unexpected, scale=1, predict_compact_batch=predict_compact)
    assert compact.chains == dense.chains
    assert compact.model_calls == dense.model_calls
    assert compact.observations[-1].prepared.requested_box == dense.observations[-1].prepared.requested_box


def test_compact_prediction_requires_valid_movement_statistics():
    fields = np.zeros((9, 8, 13), dtype=np.float32)
    mask = np.ones((8, 13), dtype=bool)
    prediction = compact_from_fields(fields, mask)
    np.testing.assert_array_equal(prediction.occupancy_statistics, np.zeros(5))
    assert prediction.occupancy is None
    for invalid in (None, np.zeros(4), np.full(5, np.nan), np.full(5, 1.1)):
        with pytest.raises(ValueError, match="occupancy movement statistics"):
            validate_compact_prediction(replace(prediction, occupancy_statistics=invalid), mask.shape)
