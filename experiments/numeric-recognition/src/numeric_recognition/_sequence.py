"""Shared validation of horizontal sequence contracts."""

import torch
from torch import Tensor

from .labels import NUM_CLASSES


def validate_widths(widths: Tensor | None, batch_size: int, width: int) -> Tensor:
    """Return CPU int64 lengths for nonempty, right-padded sequences."""
    if widths is None:
        return torch.full((batch_size,), width, dtype=torch.int64)
    if (not isinstance(widths, Tensor) or widths.dtype != torch.int64
            or widths.shape != (batch_size,)):
        raise ValueError("Expected int64 widths with shape (B,)")
    lengths = widths.detach().cpu()
    if torch.any((lengths < 1) | (lengths > width)).item():
        raise ValueError(f"Widths must be in [1, {width}]")
    return lengths


def validate_logits(logits: Tensor) -> None:
    if (logits.ndim != 3 or logits.shape[0] < 1 or logits.shape[1] < 1
            or logits.shape[2] != NUM_CLASSES):
        raise ValueError(f"Expected nonempty logits with shape (B, W, {NUM_CLASSES})")
    if not logits.is_floating_point():
        raise TypeError("Expected floating-point character logits")
