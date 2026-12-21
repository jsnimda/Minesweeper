"""Diagnostic predictions are separate from the authoritative compact result."""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from recognition_lab.inspection.dense_inspection import (
    CHANNEL_MODES, CHANNEL_NAMES, DenseRequest, channel_image, prediction_overview,
    overview_size, predict_dense, unavailable_reason,
)
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.provenance import GeometryProvenance
from recognition_lab.models.identity import ModelIdentity
from tests.support.observations import example, nodes


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, tensor):
        assert not self.training and torch.is_inference_mode_enabled()
        self.inputs.append(tensor.clone())
        return torch.arange(-4, 5, device=tensor.device, dtype=tensor.dtype)[None, :, None, None].expand(
            tensor.shape[0], 9, *tensor.shape[2:])


def fixture():
    result, trials, boundary = example()
    result.geometry_provenance = GeometryProvenance('auto', 'cpu', '/model/phase.pt', 7, 0, 8, 'abc', 'available')
    selection = RecognitionSelection(); selection.replace(result)
    groups = nodes(selection.snapshot)
    pipeline = SimpleNamespace(phase=Model(), phase_id=7, phase_path=Path('/model/phase.pt'),
                               phase_identity=ModelIdentity('abc', 'available'))
    selection.select(groups['preliminary'].children[0].id)
    return selection, pipeline, groups, trials, boundary


def test_dense_uses_exact_retained_input_and_activated_channels():
    selection, pipeline, groups, trials, boundary = fixture()
    request = DenseRequest.capture(selection, pipeline)
    assert request.tile is trials[0].prepared
    assert request.provenance.resolved_device == 'cpu'
    original = selection.snapshot.result
    prediction = predict_dense(pipeline, request)
    assert prediction.request is request and request.is_current(selection, pipeline)
    assert len(pipeline.phase.inputs) == 1
    expected = np.asarray(trials[0].prepared.image).transpose(2, 0, 1).astype(np.float32) / 255
    np.testing.assert_array_equal(pipeline.phase.inputs[0].numpy()[0], expected)
    logits = np.arange(-4, 5, dtype=np.float32)
    expected = np.r_[np.tanh(logits[:4]), 1 / (1 + np.exp(-logits[4:]))]
    np.testing.assert_allclose(prediction.fields[:, 0, 0], expected, atol=1e-7)
    assert prediction.fields.shape == (9, 40, 40) and prediction.fields.dtype == np.float32
    assert not prediction.fields.flags.writeable and prediction.payload_bytes == 9 * 40 * 40 * 4
    assert prediction.duration_ms >= 0
    assert selection.snapshot.result is original and selection.dense_prediction is None
    assert selection.snapshot.resolve(selection.selected) is trials[0]


def test_retry_and_empty_observation_permissions():
    selection, pipeline, groups, _, boundary = fixture()
    selection.select(groups['observations'].children[1].id)
    assert DenseRequest.capture(selection, pipeline).tile is boundary.observations[1].prepared
    selection.select(groups['observations'].children[2].id)
    assert 'did not undergo' in unavailable_reason(selection, pipeline)
    with pytest.raises(ValueError, match='did not undergo'):
        DenseRequest.capture(selection, pipeline)
    selection.select(groups['observations'].id)
    assert 'Select' in unavailable_reason(selection, pipeline)


@pytest.mark.parametrize('change', ['load_id', 'path', 'sha', 'unload', 'provenance'])
def test_model_provenance_guard(change):
    selection, pipeline, _, _, _ = fixture()
    request = DenseRequest.capture(selection, pipeline)
    if change == 'load_id': pipeline.phase_id += 1
    elif change == 'path': pipeline.phase_path = Path('/model/new.pt')
    elif change == 'sha': pipeline.phase_identity = ModelIdentity('def', 'available')
    elif change == 'unload': pipeline.phase = None
    else: selection.snapshot.result.geometry_provenance = None
    assert not request.is_current(selection, pipeline)
    assert unavailable_reason(selection, pipeline)
    if change != 'provenance':
        with pytest.raises(ValueError, match='original geometry model'):
            predict_dense(pipeline, request)
    if pipeline.phase is not None:
        assert not pipeline.phase.inputs


def test_selection_revision_blocks_away_and_back_and_snapshot_replacement():
    selection, pipeline, groups, _, _ = fixture()
    original_id = selection.selected
    request = DenseRequest.capture(selection, pipeline)
    prediction = predict_dense(pipeline, request)
    selection.dense_prediction = prediction
    selection.select(original_id)
    assert selection.dense_prediction is prediction and request.is_current(selection, pipeline)
    selection.select(groups['observations'].children[0].id)
    assert selection.dense_prediction is None
    selection.select(original_id)
    assert not request.is_current(selection, pipeline)
    current = DenseRequest.capture(selection, pipeline)
    selection.replace(selection.snapshot.result)
    assert not current.is_current(selection, pipeline) and selection.dense_prediction is None


@pytest.mark.parametrize('invalid', ['shape', 'nan', 'inf'])
def test_invalid_logits_rejected(invalid):
    selection, pipeline, _, _, _ = fixture()
    class Invalid(Model):
        def forward(self, tensor):
            out = super().forward(tensor).clone()
            if invalid == 'shape': return out[:, :8]
            out[0, 0, 0, 0] = float(invalid)
            return out
    pipeline.phase = Invalid()
    request = DenseRequest.capture(selection, pipeline)
    with pytest.raises(ValueError if invalid == 'shape' else FloatingPointError):
        predict_dense(pipeline, request)
    assert selection.dense_prediction is None


@pytest.mark.parametrize('channel', range(4, 9), ids=CHANNEL_MODES[4:])
def test_probability_channels_use_fixed_grayscale(channel):
    fields = np.zeros((9, 1, 5), dtype=np.float32)
    fields[channel, 0] = [-1, 0, .5, 1, 2]
    image = channel_image(fields, channel)
    pixels = np.asarray(image)
    assert image.mode == 'RGB' and image.size == (5, 1)
    assert pixels.dtype == np.uint8
    assert pixels[0].tolist() == [[0, 0, 0], [0, 0, 0], [128, 128, 128], [255, 255, 255], [255, 255, 255]]


def test_fixed_phase_colors_and_overview_preserve_native_pixels():
    fields = np.zeros((9, 40, 42), dtype=np.float32)
    fields[0, 0, :3] = [-1, 0, 1]
    fields[4:, 0, :3] = [0, .5, 1]
    assert np.asarray(channel_image(fields, 0))[0, :3].tolist() == [[0, 0, 255], [255, 255, 255], [255, 0, 0]]
    sheet = prediction_overview(fields)
    assert sheet.size == overview_size(42, 40)
    for i, _ in enumerate(CHANNEL_NAMES):
        x, y = 4 + i % 3 * 46, 24 + i // 3 * 64
        np.testing.assert_array_equal(np.asarray(sheet.crop((x, y, x+42, y+40))), np.asarray(channel_image(fields, i)))
    with pytest.raises(ValueError): channel_image(fields, 9)
