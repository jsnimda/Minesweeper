import pytest
import torch

from cell_recognition.labels import VISIBLE_CLASSES
from cell_recognition.models import CellEncoder, IndependentCellCNN


@pytest.fixture
def cells():
    return torch.rand((3, 3, 32, 32), generator=torch.Generator().manual_seed(0))


def test_encoder_shapes_and_parameter_count(cells):
    encoder = CellEncoder()
    assert sum(p.numel() for p in encoder.parameters() if p.requires_grad) == 137_680

    with torch.no_grad():
        features = encoder.block1(cells)
        assert features.shape == (3, 16, 16, 16)
        features = encoder.block2(features)
        assert features.shape == (3, 32, 8, 8)
        features = encoder.block3(features)
        assert features.shape == (3, 64, 4, 4)
        assert encoder.flatten(features).shape == (3, 1024)
        embedding = encoder(cells)
    assert embedding.shape == (3, 64)
    assert torch.isfinite(embedding).all()


def test_classifier_shapes_and_parameter_count(cells):
    model = IndependentCellCNN()
    num_classes = len(VISIBLE_CLASSES)
    assert num_classes == 16
    assert isinstance(model.encoder, CellEncoder)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 138_720

    with torch.no_grad():
        single = model(cells[:1])
        batch = model(cells)
    assert single.shape == (1, num_classes)
    assert batch.shape == (3, num_classes)
    assert torch.isfinite(single).all()
    assert torch.isfinite(batch).all()


def test_classifier_returns_raw_logits(cells):
    model = IndependentCellCNN()
    expected = torch.linspace(-1.0, 1.0, len(VISIBLE_CLASSES))
    with torch.no_grad():
        model.head.weight.zero_()
        model.head.bias.copy_(expected)
        logits = model(cells)
    torch.testing.assert_close(logits, expected.expand(len(cells), -1))


def test_gradients_reach_encoder_and_head(cells):
    model = IndependentCellCNN()
    # Keep ReLUs active so gradient checks are independent of initialization.
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(0.01)

    model(cells).sum().backward()

    for name, parameter in model.named_parameters():
        assert parameter.grad is not None, name
        assert torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


def test_classifier_is_independent_of_batch_composition_and_order(cells):
    model = IndependentCellCNN()
    permutation = torch.tensor([2, 0, 1])
    with torch.no_grad():
        batch = model(cells)
        singles = torch.cat([model(cell) for cell in cells.split(1)])
        permuted = model(cells[permutation])

    torch.testing.assert_close(batch, singles, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(permuted, batch[permutation], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("model_class", [CellEncoder, IndependentCellCNN])
@pytest.mark.parametrize("shape", [
    (3, 32, 32), (2, 1, 3, 32, 32), (2, 1, 32, 32), (2, 3, 32, 24),
])
def test_rejects_incompatible_input_shapes(model_class, shape):
    with pytest.raises(ValueError, match=r"Expected NCHW RGB input of shape \(N, 3, 32, 32\)"):
        model_class()(torch.zeros(shape))


def test_rejects_nonfloating_input():
    with pytest.raises(TypeError, match="Expected floating-point RGB input"):
        CellEncoder()(torch.zeros((1, 3, 32, 32), dtype=torch.uint8))


def test_legacy_taxonomy_is_not_silently_reinterpreted():
    from cell_recognition.models import ModelSpec

    with pytest.raises(ValueError, match='canonical-visible-v2'):
        ModelSpec(output_taxonomy='canonical-visible-v1')
