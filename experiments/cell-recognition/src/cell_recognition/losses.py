"""Factorized cell classification loss, independent of training orchestration."""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .labels import CONTENT_CLASSES, SURFACE_CLASSES
from .models.dual_head import DualHeadOutput


@dataclass(frozen=True)
class DualHeadLoss:
    loss: Tensor
    surface_loss: Tensor | None
    content_loss: Tensor
    surface_loss_sum: Tensor
    content_loss_sum: Tensor
    surface_count: int
    content_count: int


def dual_head_cross_entropy(
    output: DualHeadOutput, surface: Tensor, content: Tensor,
    surface_valid: Tensor, extraction_valid: Tensor,
) -> DualHeadLoss:
    """Sum component means. Missing surface supervision has a zero sum and None mean.

    Target and mask tensors may reside on a different device from the logits.
    Only selected targets are checked and used, so ignored targets stay ignored.
    """
    s, c = output
    if (s.ndim != 2 or c.ndim != 2 or s.shape[1] != len(SURFACE_CLASSES)
            or c.shape != (s.shape[0], len(CONTENT_CLASSES))
            or s.dtype != torch.float32 or c.dtype != torch.float32 or s.device != c.device):
        raise ValueError("Expected aligned float32 surface and content logits on the same device")
    n = s.shape[0]
    for name, value, dtype in (("surface", surface, torch.int64), ("content", content, torch.int64),
                               ("surface_valid", surface_valid, torch.bool),
                               ("extraction_valid", extraction_valid, torch.bool)):
        if value.shape != (n,) or value.dtype != dtype:
            raise ValueError(f"Expected {name} with shape (N,) and dtype {dtype}")
    content_indices = extraction_valid.nonzero(as_tuple=True)[0]
    content_count = content_indices.numel()
    if not content_count:
        raise ValueError("Batch has no extraction-valid supervision")
    surface_indices = (extraction_valid.to(surface_valid.device) & surface_valid).nonzero(as_tuple=True)[0]

    def component(logits: Tensor, targets: Tensor, indices: Tensor, classes: int) -> Tensor:
        selected = targets.index_select(0, indices.to(targets.device))
        if ((selected < 0) | (selected >= classes)).any().item():
            raise ValueError("Supervised targets must be canonical class IDs")
        return F.cross_entropy(logits.index_select(0, indices.to(logits.device)),
                               selected.to(logits.device), reduction="sum")

    content_sum = component(c, content, content_indices, len(CONTENT_CLASSES))
    count = surface_indices.numel()
    surface_sum = component(s, surface, surface_indices, len(SURFACE_CLASSES)) if count else s.sum() * 0
    surface_mean = surface_sum / count if count else None
    content_mean = content_sum / content_count
    return DualHeadLoss(content_mean + (surface_mean if count else surface_sum), surface_mean,
                        content_mean, surface_sum, content_sum, count, content_count)
