"""Axial context and model contracts, for manual verification."""
import io

import pytest
import torch

from grid_geometry.models.unet import PhaseGridUNet
from grid_geometry.models.axial import PhaseGridUNetAxial
from grid_geometry.models.unet import BASELINE_MODEL_ID, REPRESENTATION_ID, load_phase_weights
from grid_geometry.models.axial import AxialAttention, AxialContext


@pytest.mark.parametrize('shape', [(1, 3, 384, 384), (1, 3, 32, 56)])
def test_output_shape(shape):
    model = PhaseGridUNetAxial().eval()
    with torch.no_grad():
        output = model(torch.randn(shape))
    assert output.shape == (shape[0], 9, *shape[2:])
    assert torch.isfinite(output).all()


def test_invalid_shapes_and_v1_checkpoint_identity():
    model = PhaseGridUNetAxial()
    with pytest.raises(ValueError, match='RGB input'):
        model(torch.zeros(1, 3, 24, 25))
    v1 = PhaseGridUNet()
    assert sum(p.numel() for p in v1.parameters()) == 487433
    load_phase_weights(v1, {'model_id': BASELINE_MODEL_ID, 'representation_id': REPRESENTATION_ID, 'model': v1.state_dict()})
    with pytest.raises(RuntimeError):
        load_phase_weights(model, {'model_id': BASELINE_MODEL_ID, 'representation_id': REPRESENTATION_ID, 'model': v1.state_dict()})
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


def test_model_backward_and_state_dict_roundtrip():
    torch.manual_seed(2)
    model = PhaseGridUNetAxial(max_relative_distance=3)
    x = torch.randn(1, 3, 16, 24)
    logits = model(x)
    assert torch.isfinite(logits).all()
    logits.square().mean().backward()
    for parameter in (model.enc1.layers[0].weight, model.context.horizontal.qkv.weight,
                      model.context.vertical.qkv.weight, model.segmentation_head.weight):
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer); buffer.seek(0)
    restored = PhaseGridUNetAxial(max_relative_distance=3)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(restored(x), model(x))


@pytest.mark.parametrize("model_class", [PhaseGridUNet, PhaseGridUNetAxial])
def test_shared_model_shapes_and_invalid_inputs(model_class):
    model = model_class()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, 16, 24)).shape == (1, 9, 16, 24)
    for shape in [(3, 16, 24), (1, 1, 16, 24), (1, 3, 0, 24), (1, 3, 16, 25)]:
        with pytest.raises(ValueError, match="RGB input"):
            model(torch.zeros(shape))


def test_parameter_structure_and_counts():
    baseline = PhaseGridUNet()
    axial = PhaseGridUNetAxial()
    baseline_state = baseline.state_dict()
    axial_state = axial.state_dict()
    assert sum(p.numel() for p in baseline.parameters()) == 487433
    assert sum(p.numel() for p in axial.parameters()) == 555009
    assert all(axial_state[key].shape == value.shape for key, value in baseline_state.items())
    assert set(axial_state) - set(baseline_state) == {
        "context.reduce.weight", "context.reduce.bias",
        "context.horizontal_norm.weight", "context.horizontal_norm.bias",
        "context.horizontal.relative_bias", "context.horizontal.qkv.weight",
        "context.horizontal.qkv.bias", "context.horizontal.projection.weight",
        "context.horizontal.projection.bias",
        "context.vertical_norm.weight", "context.vertical_norm.bias",
        "context.vertical.relative_bias", "context.vertical.qkv.weight",
        "context.vertical.qkv.bias", "context.vertical.projection.weight",
        "context.vertical.projection.bias",
        "context.ffn_norm.weight", "context.ffn_norm.bias",
        "context.ffn.0.weight", "context.ffn.0.bias",
        "context.ffn.2.weight", "context.ffn.2.bias",
        "context.expand.weight", "context.expand.bias",
    }


def test_historical_axial_identifier_is_rejected():
    from grid_geometry.models.factory import checkpoint_spec

    with pytest.raises(ValueError, match="unknown phase architecture"):
        checkpoint_spec({
            "model_id": "PhaseGridUNetV2",
            "representation_id": REPRESENTATION_ID,
            "architecture_parameters": {"max_relative_distance": 47},
        })
