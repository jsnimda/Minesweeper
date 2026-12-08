"""Model family contracts, independent of the five-channel pipeline."""

import pytest
import torch
from torch import nn

from grid_geometry.phase.models.axial import AxialContext, PhaseGridUNetAxial
from grid_geometry.phase.models.dilated import DilatedContext, PhaseGridUNetDilated
from grid_geometry.phase.models.directional import DirectionalHead, PhaseGridUNetDirectional
from grid_geometry.phase.models.factory import architecture_spec, create_model, load_checkpoint_model
from grid_geometry.phase.models.lattice import PhaseGridUNetLattice
from grid_geometry.phase.models.unet import PhaseGridUNet, REPRESENTATION_ID


CASES = [
    ("PhaseGridUNet", PhaseGridUNet, nn.Identity, nn.Conv2d),
    ("PhaseGridUNetAxial", PhaseGridUNetAxial, AxialContext, nn.Conv2d),
    ("PhaseGridUNetDilated", PhaseGridUNetDilated, DilatedContext, nn.Conv2d),
    ("PhaseGridUNetDirectional", PhaseGridUNetDirectional, nn.Identity, DirectionalHead),
    ("PhaseGridUNetLattice", PhaseGridUNetLattice, DilatedContext, DirectionalHead),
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
