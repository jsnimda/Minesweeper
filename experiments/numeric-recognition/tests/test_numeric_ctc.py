import pytest
import torch
from torch.nn import functional as F

from numeric_recognition.models import NUMERIC_CTC_ARCHITECTURE, NumericCTCNet
from numeric_recognition.models.numeric_ctc import _pool_height
from numeric_recognition.loss import ctc_loss


def test_architecture_contract():
    model = NumericCTCNet()
    assert NUMERIC_CTC_ARCHITECTURE == "numeric-ctc-net-v1"
    assert sum(parameter.numel() for parameter in model.parameters()) == 116125
    assert [(layer.in_channels, layer.out_channels, layer.stride) for layer in model.convolutions] == [
        (3, 16, (1, 1)), (16, 16, (2, 1)), (16, 32, (1, 1)),
        (32, 32, (2, 1)), (32, 64, (1, 1)),
    ]
    assert [layer.dilation for layer in model.sequence] == [(1,), (2,), (4,), (8,)]
    receptive_field = 1 + sum(layer.kernel_size[1] - 1 for layer in model.convolutions)
    receptive_field += sum((layer.kernel_size[0] - 1) * layer.dilation[0] for layer in model.sequence)
    assert receptive_field == 41


@pytest.mark.parametrize("height", range(8, 49))
def test_all_supported_heights(height):
    model = NumericCTCNet().eval()
    with torch.no_grad():
        logits = model(torch.rand(2, 3, height, 2 * height + 1))
    assert logits.shape == (2, 2 * height + 1, 13)
    assert torch.isfinite(logits).all()


@pytest.mark.parametrize("width", [1, 2, 5, 32, 79, 513])
def test_variable_width(width):
    with torch.no_grad():
        result = NumericCTCNet()(torch.rand(1, 3, 9, width))
    assert result.shape == (1, width, 13)


@pytest.mark.parametrize("shape", [(3, 8, 16), (0, 3, 8, 16), (1, 1, 8, 16),
                                   (1, 3, 7, 16), (1, 3, 49, 16), (1, 3, 8, 0)])
def test_invalid_image_shape(shape):
    with pytest.raises(ValueError, match="NCHW RGB"):
        NumericCTCNet()(torch.zeros(shape))


def test_integer_input_rejected():
    with pytest.raises(TypeError, match="floating-point"):
        NumericCTCNet()(torch.zeros(1, 3, 8, 16, dtype=torch.uint8))


@pytest.mark.parametrize("widths", [torch.tensor([0, 8]), torch.tensor([8, 17]),
                                    torch.tensor([8]), torch.tensor([[8], [8]]),
                                    torch.tensor([8., 8.]), torch.tensor([True, True])])
def test_invalid_widths(widths):
    with pytest.raises(ValueError, match="[Ww]idths|widths"):
        NumericCTCNet()(torch.rand(2, 3, 8, 16), widths)


@pytest.mark.parametrize("height", range(2, 49))
def test_vertical_pooling_matches_native_forward_and_backward(height):
    generator = torch.Generator().manual_seed(42)
    x = torch.rand(2, 3, height, 7, dtype=torch.float64,
                   generator=generator, requires_grad=True)
    actual = _pool_height(x)
    expected = F.adaptive_avg_pool2d(x, (2, 7))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    grad = torch.rand(actual.shape, dtype=x.dtype, generator=generator)
    actual_grad, = torch.autograd.grad(actual, x, grad)
    expected_grad, = torch.autograd.grad(expected, x, grad)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("height", [8, 15, 48])
def test_padded_logits_match_independent_execution(height):
    torch.manual_seed(42)
    model = NumericCTCNet().eval()
    widths = torch.tensor([1, 17, 43])
    images = torch.rand(3, 3, height, 49)
    for index, width in enumerate(widths.tolist()):
        images[index, ..., width:] = float("nan")
    with torch.no_grad():
        actual = model(images, widths)
        for index, width in enumerate(widths.tolist()):
            expected = model(images[index:index + 1, ..., :width])
            torch.testing.assert_close(actual[index:index + 1, :width], expected,
                                       rtol=1e-5, atol=1e-6)
            assert torch.count_nonzero(actual[index, width:]) == 0


def test_explicit_full_widths_equal_unpadded():
    model = NumericCTCNet().eval()
    images = torch.rand(2, 3, 11, 19)
    with torch.no_grad():
        torch.testing.assert_close(model(images, torch.tensor([19, 19])), model(images), rtol=0, atol=0)


def test_padded_ctc_gradients_match_independent_execution():
    torch.manual_seed(42)
    model = NumericCTCNet().double()
    widths = torch.tensor([7, 23])
    texts = ["000", "12:34"]
    images = torch.rand(2, 3, 15, 29, dtype=torch.float64, requires_grad=True)
    parameters = tuple(model.parameters())
    actual = ctc_loss(model(images, widths), texts, widths, reduction="sum")
    actual_grads = torch.autograd.grad(actual, (images, *parameters))
    expected = sum(ctc_loss(model(images[i:i + 1, ..., :width]), [text], reduction="sum")
                   for i, (width, text) in enumerate(zip(widths.tolist(), texts, strict=True)))
    expected_grads = torch.autograd.grad(expected, (images, *parameters))
    torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-10)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        assert torch.isfinite(actual_grad).all()
        torch.testing.assert_close(actual_grad, expected_grad, atol=1e-9, rtol=1e-9)
    for index, width in enumerate(widths.tolist()):
        assert torch.count_nonzero(actual_grads[0][index, ..., width:]) == 0


@pytest.mark.parametrize("device", [
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")),
])
def test_accelerator_forward_and_ctc_backward(device):
    torch.manual_seed(42)
    cpu_model = NumericCTCNet().eval()
    model = NumericCTCNet().to(device).eval()
    model.load_state_dict(cpu_model.state_dict())
    images = torch.rand(2, 3, 13, 31)
    widths = torch.tensor([17, 31])
    inputs = images.to(device).requires_grad_()
    actual = model(inputs, widths)
    expected = cpu_model(images, widths)
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-5, rtol=1e-4)
    loss = ctc_loss(actual, ["000", "12:34"], widths)
    assert loss.device.type == device
    assert torch.isfinite(loss).item()
    loss.backward()
    assert torch.isfinite(inputs.grad).all().item()
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all().item(), name
