"""Multi-scale local cell encoder with variable spatial input dimensions."""

import torch
from torch import Tensor, nn


def _adaptive_pool_axis(images: Tensor, output_length: int, dim: int) -> Tensor:
    """Average the same (possibly overlapping) bins as PyTorch adaptive pooling."""
    length = images.shape[dim]
    bins = []
    for i in range(output_length):
        start = i * length // output_length
        stop = ((i + 1) * length + output_length - 1) // output_length
        bins.append(images.narrow(dim, start, stop - start).mean(dim=dim))
    return torch.stack(bins, dim=dim)


def _adaptive_pool_separable(images: Tensor, output_size: tuple[int, int]) -> Tensor:
    # Averaging rectangular bins is separable, including overlapping bins.
    # Slices, mean and stack retain autograd and stay on the input device.
    height, width = output_size
    return _adaptive_pool_axis(_adaptive_pool_axis(images, width, -1), height, -2)


class _MPSCompatibleAdaptiveAvgPool2d(nn.AdaptiveAvgPool2d):
    """Keep native pooling except for non-divisible spatial sizes on MPS."""

    def forward(self, images: Tensor) -> Tensor:
        height, width = self.output_size
        if images.device.type == "mps" and (
            images.shape[-2] % height or images.shape[-1] % width
        ):
            return _adaptive_pool_separable(images, (height, width))
        return super().forward(images)


class AdaptiveCellEncoder(nn.Module):
    """Map normalized float RGB (N, 3, H, W) cells to (N, 128).

    Each spatial axis independently supports integer sizes 8 through 32.
    The caller selects the extraction dimensions; no input resizing is done here.
    """

    min_input_size = 8
    max_input_size = 32
    embedding_dim = 128

    def __init__(self) -> None:
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(16, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
        )
        self.pool1 = _MPSCompatibleAdaptiveAvgPool2d((4, 4))
        self.pool2 = _MPSCompatibleAdaptiveAvgPool2d((2, 2))
        self.pool3 = _MPSCompatibleAdaptiveAvgPool2d((2, 2))
        self.projection = nn.Sequential(nn.Linear(640, self.embedding_dim), nn.ReLU())

    def forward(self, images: Tensor) -> Tensor:
        if (images.ndim != 4 or images.shape[1] != 3
                or not all(self.min_input_size <= size <= self.max_input_size
                           for size in images.shape[2:])):
            raise ValueError(f"Expected NCHW RGB input with H and W in [8, 32], got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError(f"Expected floating-point RGB input, got {images.dtype}")
        fine = self.block1(images)
        intermediate = self.block2(fine)
        deep = self.block3(intermediate)
        pooled = torch.cat((self.pool1(fine).flatten(1),
                            self.pool2(intermediate).flatten(1),
                            self.pool3(deep).flatten(1)), dim=1)
        return self.projection(pooled)
