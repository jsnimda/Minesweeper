"""Axial context and model contracts, for manual verification."""
import io

import pytest
import torch

from grid_geometry.phase import PhaseGridUNet, PhaseGridUNetV2, phase_predictions
from grid_geometry.phase.loss import phase_loss
from grid_geometry.phase.model import MODEL_ID, REPRESENTATION_ID, load_phase_weights
from grid_geometry.phase.model_v2 import AxialAttention, AxialContext


@pytest.mark.parametrize('shape', [(1, 3, 384, 384), (1, 3, 32, 56)])
def test_output_shape_and_activation(shape):
    model = PhaseGridUNetV2().eval()
    with torch.no_grad():
        output = model(torch.randn(shape))
    assert output.shape == (shape[0], 5, *shape[2:])
    assert torch.isfinite(output).all()
    activated = phase_predictions(output)
    assert (activated[:, :4].abs() <= 1).all()
    assert ((activated[:, 4] >= 0) & (activated[:, 4] <= 1)).all()


def test_invalid_shapes_and_v1_checkpoint_identity():
    model = PhaseGridUNetV2()
    with pytest.raises(ValueError, match='RGB input'):
        model(torch.zeros(1, 3, 24, 25))
    v1 = PhaseGridUNet()
    assert sum(p.numel() for p in v1.parameters()) == 487365
    load_phase_weights(v1, {'model_id': MODEL_ID, 'representation_id': REPRESENTATION_ID, 'model': v1.state_dict()})
    with pytest.raises(RuntimeError):
        load_phase_weights(model, {'model_id': MODEL_ID, 'representation_id': REPRESENTATION_ID, 'model': v1.state_dict()})
    with pytest.raises(RuntimeError):
        v1.load_state_dict(model.state_dict())


@pytest.mark.parametrize('axis', ['horizontal', 'vertical'])
def test_axis_isolation_and_shape(axis):
    attention = AxialAttention(axis)
    # Uniform attention, with value and output projections equal to identity.
    with torch.no_grad():
        attention.qkv.weight.zero_(); attention.qkv.bias.zero_()
        attention.qkv.weight[128:].copy_(torch.eye(64))
        attention.projection.weight.copy_(torch.eye(64)); attention.projection.bias.zero_()
    x = torch.zeros(1, 3, 5, 64)
    x[0, 1, 2, 0] = 1
    output = attention(x)
    assert output.shape == x.shape
    expected = torch.zeros_like(output)
    if axis == 'horizontal': expected[0, 1, :, 0] = 1 / 5
    else: expected[0, :, 2, 0] = 1 / 3
    torch.testing.assert_close(output, expected)


def test_signed_bias_and_distance_clipping():
    attention = AxialAttention('horizontal', max_relative_distance=2)
    with torch.no_grad():
        attention.relative_bias.copy_(torch.arange(5).repeat(4, 1))
    bias = attention.bias(5, torch.device('cpu'))
    assert bias.shape == (4, 5, 5)
    assert bias[0, 0, 1] == 3 and bias[0, 1, 0] == 1
    assert bias[0, 0, 4] == 4 and bias[0, 4, 0] == 0
    assert AxialAttention('vertical', 0).bias(7, torch.device('cpu')).shape == (4, 7, 7)
    with pytest.raises(ValueError): AxialAttention('bad')
    with pytest.raises(ValueError): AxialAttention('vertical', -1)


def test_context_connectivity_and_attention_gradients():
    torch.manual_seed(7)
    context = AxialContext()
    x = torch.randn(1, 128, 3, 5, requires_grad=True)
    out = context(x)
    assert out.shape == x.shape and torch.isfinite(out).all()
    out[0, 0, 0, 0].backward()
    assert x.grad[0, :, 2, 4].abs().sum() > 0
    for attention in (context.horizontal, context.vertical):
        assert attention.qkv.weight.grad is not None
        assert attention.qkv.weight.grad.abs().sum() > 0
        assert attention.relative_bias.grad is not None
        assert torch.isfinite(attention.relative_bias.grad).all()


def test_model_backward_loss_and_state_dict_roundtrip():
    torch.manual_seed(2)
    model = PhaseGridUNetV2(max_relative_distance=3)
    x = torch.randn(1, 3, 16, 24)
    logits = model(x)
    targets = torch.rand_like(logits)
    mask = torch.ones((1, 16, 24), dtype=torch.bool)
    loss = phase_loss(logits, targets, mask, mask)
    assert torch.isfinite(loss.total)
    loss.total.backward()
    for parameter in (model.enc1.layers[0].weight, model.context.horizontal.qkv.weight,
                      model.context.vertical.qkv.weight, model.segmentation_head.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer); buffer.seek(0)
    restored = PhaseGridUNetV2(max_relative_distance=3)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x))
