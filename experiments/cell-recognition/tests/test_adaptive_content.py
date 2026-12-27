from io import BytesIO

import pytest
import torch

from cell_recognition.labels import CONTENT_CLASSES, VISIBLE_CLASSES, encode_cell_targets
from cell_recognition.models import AdaptiveContentNet, ModelSpec, create_model
from cell_recognition.models.architecture import (
    ADAPTIVE_SURFACE_FILM_ARCHITECTURE,
    ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
)


@pytest.mark.parametrize("height,width", [(8, 8), (16, 16), (24, 24), (32, 32), (17, 17), (9, 31)])
def test_content_logits(height, width):
    model = AdaptiveContentNet().eval()
    images = torch.rand(3, 3, height, width)
    with torch.inference_mode():
        logits = model(images)
        assert logits.shape == (3, len(CONTENT_CLASSES)) == (3, 15)
        assert torch.isfinite(logits).all()
        torch.testing.assert_close(logits[:1], model(images[:1]))


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")
)])
def test_content_backward(device):
    model = AdaptiveContentNet().to(device)
    # Keep every ReLU active and give the target classes distinct influence
    # on the upstream gradient by connecting only class zero to the features.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)
        model.content_head.weight.zero_()
        model.content_head.weight[0].fill_(0.01)
    logits = model(torch.ones(4, 3, 13, 19, device=device))
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 9, 14], device=device))
    assert torch.isfinite(loss)
    loss.backward()
    for module in (model.encoder, model.content_projection, model.content_head):
        for parameter in module.parameters():
            assert parameter.grad is not None
            assert torch.isfinite(parameter.grad).all()
    assert model.encoder.block1[0].weight.grad.abs().sum() > 0
    assert model.encoder.projection[0].weight.grad.abs().sum() > 0
    assert model.content_projection[0].weight.grad.abs().sum() > 0
    assert model.content_head.bias.grad.abs().sum() > 0


def test_state_round_trip_and_independent_parameters():
    original = AdaptiveContentNet().eval()
    restored = AdaptiveContentNet().eval()
    buffer = BytesIO()
    torch.save(original.state_dict(), buffer)
    buffer.seek(0)
    restored.load_state_dict(torch.load(buffer, weights_only=True))
    for left, right in zip(original.parameters(), restored.parameters(), strict=True):
        assert left.data_ptr() != right.data_ptr()
    images = torch.rand(2, 3, 21, 16)
    torch.testing.assert_close(original(images), restored(images))


def test_blank_content_targets():
    states = [[VISIBLE_CLASSES.index(name) for name in ("hidden", "revealed_empty")]]
    assert CONTENT_CLASSES[0] == "none"
    assert encode_cell_targets(states).content.tolist() == [[0, 0]]


@pytest.mark.parametrize("architecture", [
    ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE,
])
def test_registered_content_path_equivalence(architecture):
    complete = create_model(ModelSpec(architecture=architecture))
    standalone = AdaptiveContentNet()
    for name, module in standalone.named_children():
        module.load_state_dict(getattr(complete, name).state_dict())
    images = torch.rand(2, 3, 16, 16)
    torch.testing.assert_close(standalone(images), complete.classify_content(complete.encoder(images)))


def test_content_only_model_outside_complete_registry():
    with pytest.raises(ValueError, match="Unknown cell-recognition architecture"):
        ModelSpec(architecture="adaptive-content-net-v1")
