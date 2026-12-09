"""Model family contracts for the nine-channel pipeline."""

import pytest
import torch
from torch import nn

from grid_geometry.models.axial import AxialContext, PhaseGridUNetAxial
from grid_geometry.models.dilated import DilatedContext, PhaseGridUNetDilated
from grid_geometry.models.directional import DirectionalHead, PhaseGridUNetDirectional
from grid_geometry.models.factory import architecture_spec, create_model, load_checkpoint_model
from grid_geometry.models.hybrid_lite import HybridLiteHead, PhaseGridUNetHybridLite
from grid_geometry.models.lattice import PhaseGridUNetLattice
from grid_geometry.models.unet import PhaseGridUNet, REPRESENTATION_ID


CASES = [
    ("PhaseGridUNet", PhaseGridUNet, nn.Identity, nn.Conv2d),
    ("PhaseGridUNetAxial", PhaseGridUNetAxial, AxialContext, nn.Conv2d),
    ("PhaseGridUNetDilated", PhaseGridUNetDilated, DilatedContext, nn.Conv2d),
    ("PhaseGridUNetDirectional", PhaseGridUNetDirectional, nn.Identity, DirectionalHead),
    ("PhaseGridUNetLattice", PhaseGridUNetLattice, DilatedContext, DirectionalHead),
    ("PhaseGridUNetHybridLite", PhaseGridUNetHybridLite, DilatedContext, HybridLiteHead),
]


@pytest.mark.parametrize("name,model_class,context,head", CASES)
def test_model_family(name, model_class, context, head):
    model = create_model(name)
    assert type(model) is model_class
    assert isinstance(model.context, context)
    assert isinstance(model.segmentation_head, head)
    for height, width in ((16, 16), (16, 24)):
        output = model(torch.randn(1, 3, height, width))
        assert output.shape == (1, 9, height, width)
        assert torch.isfinite(output).all()
    output.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    for shape in ((3, 16, 16), (1, 2, 16, 16), (1, 3, 0, 16), (1, 3, 16, 17)):
        with pytest.raises(ValueError, match="RGB input"):
            model(torch.zeros(shape))
    _, parameters = architecture_spec(name)
    checkpoint = {
        "model_id": name,
        "representation_id": REPRESENTATION_ID,
        "architecture_parameters": parameters,
        "model": model.state_dict(),
    }
    restored = load_checkpoint_model(checkpoint)
    assert type(restored) is model_class
    restored.load_state_dict(model.state_dict(), strict=True)
    with pytest.raises(RuntimeError):
        load_checkpoint_model({**checkpoint, "model": {}})
    other = "PhaseGridUNetAxial" if name == "PhaseGridUNet" else "PhaseGridUNet"
    with pytest.raises(ValueError, match="differs"):
        load_checkpoint_model(checkpoint, expected_spec=(other, {}))


@pytest.mark.parametrize("name,parameters", [
    ("unknown", {}),
    ("PhaseGridUNet", {"context_channels": 40}),
    ("PhaseGridUNetAxial", {"max_relative_distance": True}),
    ("PhaseGridUNetDilated", {"context_channels": 0}),
    ("PhaseGridUNetDilated", {"dilations": [1, 2, 4]}),
    ("PhaseGridUNetDilated", {"dilations": [1, 2, True, 8]}),
    ("PhaseGridUNetDirectional", {"directional_kernel_size": 4}),
    ("PhaseGridUNetLattice", {"directional_kernel_size": 0}),
    ("PhaseGridUNetLattice", {"unknown": 1}),
    ("PhaseGridUNetHybridLite", {"directional_kernel_size": 4}),
    ("PhaseGridUNetHybridLite", {"context_channels": 0}),
    ("PhaseGridUNetHybridLite", {"dilations": [1, 2, 4]}),
    ("PhaseGridUNetHybridLite", {"unknown": 1}),
])
def test_invalid_parameters(name, parameters):
    with pytest.raises(ValueError):
        create_model(name, parameters)


def test_dilation_parameters_are_serializable_and_canonical():
    _, params = architecture_spec("PhaseGridUNetLattice", {"dilations": (1, 2, 4, 8)})
    assert params == {
        "context_channels": 40,
        "dilations": [1, 2, 4, 8],
        "directional_kernel_size": 15,
    }


def test_hybrid_lite_head_structure_and_channel_order():
    model = create_model("PhaseGridUNetHybridLite", {"directional_kernel_size": 7})
    head = model.segmentation_head
    for branch, kernel in ((head.x_phase, (7, 1)), (head.y_phase, (1, 7))):
        assert branch[0].kernel_size == kernel
        assert branch[0].groups == branch[0].in_channels == branch[0].out_channels == 16
        assert branch[2].kernel_size == (1, 1)
        assert branch[2].out_channels == 2
    assert head.geometry.kernel_size == (1, 1)
    assert head.geometry.out_channels == 5
    with torch.no_grad():
        for layer, values in (
            (head.x_phase[2], (0, 1)),
            (head.y_phase[2], (2, 3)),
            (head.geometry, (4, 5, 6, 7, 8)),
        ):
            layer.weight.zero_()
            layer.bias.copy_(torch.tensor(values, dtype=layer.bias.dtype))
        output = head(torch.randn(2, 16, 16, 24))
    expected = torch.arange(9, dtype=output.dtype).view(1, 9, 1, 1).expand_as(output)
    torch.testing.assert_close(output, expected)


def test_hybrid_lite_checkpoint_parameters():
    name, params = architecture_spec("PhaseGridUNetHybridLite", {
        "context_channels": 24,
        "dilations": (1, 2, 3, 4),
        "directional_kernel_size": 7,
    })
    assert params == {
        "context_channels": 24,
        "dilations": [1, 2, 3, 4],
        "directional_kernel_size": 7,
    }
    model = create_model(name, params)
    checkpoint = {
        "model_id": name,
        "representation_id": REPRESENTATION_ID,
        "architecture_parameters": params,
        "model": model.state_dict(),
    }
    restored = load_checkpoint_model(checkpoint, expected_spec=(name, params))
    assert type(restored) is PhaseGridUNetHybridLite
    with pytest.raises(ValueError, match="differs"):
        load_checkpoint_model(checkpoint, expected_spec=(name, {}))
