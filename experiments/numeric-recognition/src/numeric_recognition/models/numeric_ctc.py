"""Adaptive multiscale numeric recognition with a dilated sequence head."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .._sequence import validate_widths
from ..labels import NUM_CLASSES


NUMERIC_CTC_ARCHITECTURE = "numeric-ctc-net-v1"


def _pool_height(images: Tensor) -> Tensor:
    """Pool to two vertical bins without changing horizontal positions.

    Explicit overlapping bins for odd heights match adaptive average pooling
    and avoid non-divisible adaptive pooling restrictions on MPS.
    """
    height = images.shape[-2]
    if height == 2:
        return images
    return torch.stack((
        images[..., : (height + 1) // 2, :].mean(dim=-2),
        images[..., height // 2 :, :].mean(dim=-2),
    ), dim=-2)


def _mask_width(features: Tensor, mask: Tensor | None) -> Tensor:
    if mask is None:
        return features
    # Broadcast a (B, W) padding mask over channels and optional height.
    return features.masked_fill(mask.reshape(
        mask.shape[0], *((1,) * (features.ndim - 2)), mask.shape[1],
    ), 0)


class NumericCTCNet(nn.Module):
    """Map normalized floating-point RGB (B, 3, H, W) to logits (B, W, 13).

    H is an integer in [8, 48]; W is any positive integer. Images in a batch
    share H and may be right-padded in W. Pass their original int64 widths
    (B,) when padding is present. Padding is masked at every convolution
    boundary, so valid logits match independent unpadded execution within
    floating-point precision. Padded output logits are zero and must be
    excluded from loss and decoding using the same widths.

    No internal resizing, probability normalization or text decoding.
    """

    min_input_height = 8
    max_input_height = 48
    sequence_dim = 224

    def __init__(self) -> None:
        super().__init__()
        self.convolutions = nn.ModuleList((
            nn.Conv2d(3, 16, kernel_size=3, stride=(1, 1), padding=1),
            nn.Conv2d(16, 16, kernel_size=3, stride=(2, 1), padding=1),
            nn.Conv2d(16, 32, kernel_size=3, stride=(1, 1), padding=1),
            nn.Conv2d(32, 32, kernel_size=3, stride=(2, 1), padding=1),
            nn.Conv2d(32, 64, kernel_size=3, stride=(1, 1), padding=1),
        ))
        self.sequence = nn.ModuleList((
            nn.Conv1d(self.sequence_dim, 64, kernel_size=3, padding=1),
            nn.Conv1d(64, 64, kernel_size=3, dilation=2, padding=2),
            nn.Conv1d(64, 64, kernel_size=3, dilation=4, padding=4),
            nn.Conv1d(64, 64, kernel_size=3, dilation=8, padding=8),
        ))
        self.character_head = nn.Conv1d(64, NUM_CLASSES, kernel_size=1)

    def forward(self, images: Tensor, widths: Tensor | None = None) -> Tensor:
        if (images.ndim != 4 or images.shape[0] < 1 or images.shape[1] != 3
                or not self.min_input_height <= images.shape[2] <= self.max_input_height
                or images.shape[3] < 1):
            raise ValueError(f"Expected nonempty NCHW RGB input with H in [8, 48], got {tuple(images.shape)}")
        if not images.is_floating_point():
            raise TypeError(f"Expected floating-point RGB input, got {images.dtype}")

        mask = None
        if widths is not None:
            lengths = validate_widths(widths, images.shape[0], images.shape[-1])
            if torch.any(lengths != images.shape[-1]).item():
                mask = torch.arange(images.shape[-1], device=images.device)[None, :] >= lengths.to(images.device)[:, None]
        features = _mask_width(images, mask)
        taps = []
        for index, convolution in enumerate(self.convolutions):
            features = _mask_width(F.relu(convolution(features)), mask)
            if index in (0, 2, 4):
                taps.append(_pool_height(features).flatten(1, 2))
        features = torch.cat(taps, dim=1)
        for convolution in self.sequence:
            features = _mask_width(F.relu(convolution(features)), mask)
        return _mask_width(self.character_head(features), mask).transpose(1, 2)
