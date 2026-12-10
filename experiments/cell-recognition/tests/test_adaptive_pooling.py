"""MPS-compatible adaptive pooling must preserve native pooling semantics."""

import pytest
import torch
from torch.nn import functional as F

from cell_recognition.models import AdaptiveSurfaceFiLMNet
from cell_recognition.models.adaptive_encoder import (
    _adaptive_pool_separable,
    _MPSCompatibleAdaptiveAvgPool2d,
)


@pytest.mark.parametrize("size", [2, 4])
def test_separable_pooling_forward_and_backward(size):
    # Cover every attainable axis size, including asymmetric and overlapping bins.
    generator = torch.Generator().manual_seed(42)
    for height in range(size, 33):
        for width in (size, 13, 32, height):
            x = torch.randn(2, 3, height, width, dtype=torch.float64,
                            generator=generator, requires_grad=True)
            actual = _adaptive_pool_separable(x, (size, size))
            expected = F.adaptive_avg_pool2d(x, (size, size))
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
            grad = torch.randn(actual.shape, dtype=x.dtype, generator=generator)
            actual_grad, = torch.autograd.grad(actual, x, grad)
            expected_grad, = torch.autograd.grad(expected, x, grad)
            torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("shape", [(8, 8), (13, 17), (32, 32)])
def test_cpu_dispatch_preserves_native_pooling(shape):
    x = torch.rand(2, 3, *shape, requires_grad=True)
    actual = _MPSCompatibleAdaptiveAvgPool2d((4, 4))(x)
    expected = F.adaptive_avg_pool2d(x, (4, 4))
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable")


@requires_mps
@pytest.mark.parametrize("shape,size", [((13, 17), 4), ((7, 9), 2), ((3, 5), 2),
                                         ((12, 16), 4), ((4, 4), 2)])
def test_mps_pool_forward_and_backward(shape, size):
    cpu = torch.rand(2, 3, *shape, requires_grad=True)
    mps = cpu.detach().to("mps").requires_grad_()
    actual = _MPSCompatibleAdaptiveAvgPool2d((size, size))(mps)
    expected = F.adaptive_avg_pool2d(cpu, (size, size))
    assert actual.device.type == "mps"
    torch.testing.assert_close(actual.cpu(), expected, atol=1e-6, rtol=1e-5)
    grad = torch.rand_like(expected)
    actual.backward(grad.to("mps"))
    expected.backward(grad)
    torch.testing.assert_close(mps.grad.cpu(), cpu.grad, atol=1e-6, rtol=1e-5)


@requires_mps
def test_mps_model_trains_across_resolutions():
    model = AdaptiveSurfaceFiLMNet().to("mps")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    offsets = torch.tensor([0, 1, 3])
    valid = torch.ones(3, dtype=torch.bool, device="mps")
    # Includes native pooling, all three non-divisible stages, and rectangles.
    for height, width in [(8, 8), (9, 9), (13, 17), (21, 21), (32, 32)]:
        optimizer.zero_grad()
        images = torch.rand(3, 3, height, width, device="mps")
        result = model(images, offsets, valid)
        loss = F.cross_entropy(result.surface_logits, torch.tensor([0, 1, 0], device="mps"))
        loss = loss + F.cross_entropy(result.content_logits, torch.tensor([0, 2, 9], device="mps"))
        assert torch.isfinite(loss).item()
        loss.backward()
        for name, parameter in model.named_parameters():
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all().item(), name
        optimizer.step()
