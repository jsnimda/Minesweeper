"""Decode factorized predictions without discarding incompatible mass.

The product of head marginals is a factorized score, not a calibrated joint
distribution. Future evaluation should report surface, content and decoded
visible accuracy, invalid mass, and the two component cross-entropies
separately. Their combined loss is not comparable to visible-only CE.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn import functional as F

from .labels import CONTENT_CLASSES, SURFACE_CLASSES, valid_surface_content_pairs
from .models.dual_head import DualHeadOutput


@dataclass(frozen=True)
class VisibleDecoding:
    surface_probabilities: Tensor
    content_probabilities: Tensor
    visible_scores: Tensor
    visible_predictions: Tensor
    valid_mass: Tensor
    invalid_mass: Tensor
    conditional_visible_probabilities: Tensor
    conditional_visible_log_probabilities: Tensor


def decode_visible(output: DualHeadOutput) -> VisibleDecoding:
    """Aggregate factorized scores over canonical valid pairs, on the last axis.

    Finite logits are required. Log-space normalization keeps predictions and
    conditional probabilities meaningful even when raw valid mass underflows
    to zero. Scores use float64 on CPU/CUDA and float32 on MPS, which does not
    support float64. Beyond the working dtype's representable log range,
    conditional results are undefined and a ValueError is raised. Inputs must
    share dtype, device and batch shape.
    """
    surface, content = output
    if (surface.ndim < 1 or content.ndim < 1 or surface.shape[-1] != len(SURFACE_CLASSES)
            or content.shape[-1] != len(CONTENT_CLASSES) or surface.shape[:-1] != content.shape[:-1]
            or not surface.is_floating_point() or surface.dtype != content.dtype
            or surface.device != content.device):
        raise ValueError("Expected aligned floating-point surface and content logits")
    if not torch.isfinite(surface).all().item() or not torch.isfinite(content).all().item():
        raise ValueError("Decoder requires finite logits")
    dtype = torch.float32 if surface.device.type == "mps" else torch.float64
    s = F.log_softmax(surface.to(dtype), dim=-1)
    c = F.log_softmax(content.to(dtype), dim=-1)
    logs = torch.stack([
        torch.logsumexp(torch.stack([s[..., si] + c[..., ci] for si, ci in pairs], dim=-1), dim=-1)
        for pairs in valid_surface_content_pairs()
    ], dim=-1)
    total = torch.logsumexp(logs, dim=-1)
    if not torch.isfinite(total).all().item():
        raise ValueError("Valid log mass is outside the representable range")
    scores = logs.exp()
    valid = total.exp().clamp(max=1)
    invalid = (-torch.expm1(total)).clamp(min=0, max=1)
    conditional_logs = logs - total.unsqueeze(-1)
    return VisibleDecoding(s.exp(), c.exp(), scores, logs.argmax(dim=-1), valid, invalid,
                           conditional_logs.exp(), conditional_logs)
