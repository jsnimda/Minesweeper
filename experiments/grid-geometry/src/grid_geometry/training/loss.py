"""Masked phase regression, occupancy BCE, and balanced boundary BCE."""
from dataclasses import dataclass
import math

import torch
import torch.nn.functional as F

from ..representation import CHANNEL_COUNT


@dataclass(frozen=True)
class PhaseLoss:
    total: torch.Tensor
    phase: torch.Tensor
    occupancy: torch.Tensor
    boundary: torch.Tensor
    x: torch.Tensor
    y: torch.Tensor


def validate_loss_weight(name, value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


OCCUPANCY_OBJECTIVES = ('masked_bce', 'balanced_bce')


def validate_occupancy_objective(objective):
    if objective not in OCCUPANCY_OBJECTIVES:
        raise ValueError(f"occupancy_objective must be one of {OCCUPANCY_OBJECTIVES}")


def validate_critical_mask(critical_mask, occupancy_mask):
    if critical_mask.shape != occupancy_mask.shape:
        raise ValueError("critical mask shape must match occupancy mask")
    if critical_mask.dtype != torch.bool:
        raise ValueError("critical mask must be boolean")
    if (critical_mask & ~occupancy_mask.bool()).any():
        raise ValueError("critical mask must be a subset of occupancy mask")


def boundary_regions(logits, targets, known_mask):
    """Return soft BCE sums and counts for known support and background."""
    raw = logits[:, 5:9].float()
    target = targets[:, 5:9].float()
    known = known_mask.bool().unsqueeze(1).expand_as(target)
    support = known & (target > 0)
    background = known & (target == 0)
    bce = F.binary_cross_entropy_with_logits(raw, target, reduction="none")
    return (bce.mul(support).sum(), support.sum(),
            bce.mul(background).sum(), background.sum())


def balanced_boundary_loss(support_sum, support_count, background_sum, background_count):
    """Average present regional means; keep empty regions differentiable."""
    if not torch.is_tensor(support_sum):
        support_sum = torch.tensor(support_sum, dtype=torch.float64)
    background_sum = torch.as_tensor(background_sum, device=support_sum.device, dtype=support_sum.dtype)
    support_count = torch.as_tensor(support_count, device=support_sum.device)
    background_count = torch.as_tensor(background_count, device=support_sum.device)
    support_present = (support_count > 0).to(support_sum.dtype)
    background_present = (background_count > 0).to(support_sum.dtype)
    support_mean = support_sum / support_count.clamp_min(1)
    background_mean = background_sum / background_count.clamp_min(1)
    return (support_mean * support_present + background_mean * background_present) / (support_present + background_present).clamp_min(1)


def phase_loss(logits, targets, phase_mask, occupancy_mask, occupancy_weight=1.0, boundary_weight=1.0,
               *, critical_mask=None, occupancy_objective='masked_bce'):
    """Compute losses; balanced BCE requires a boolean critical subset of known pixels."""
    validate_loss_weight("occupancy_weight", occupancy_weight)
    validate_loss_weight("boundary_weight", boundary_weight)
    validate_occupancy_objective(occupancy_objective)
    if logits.ndim != 4 or logits.shape[1] != CHANNEL_COUNT or targets.shape != logits.shape:
        raise ValueError("expected matching (batch, 9, height, width) tensors")
    expected_mask_shape = (logits.shape[0], *logits.shape[2:])
    if phase_mask.shape != expected_mask_shape or occupancy_mask.shape != expected_mask_shape:
        raise ValueError("mask shapes must match batch and spatial dimensions")
    if critical_mask is None:
        if occupancy_objective == 'balanced_bce':
            raise ValueError("balanced occupancy objective requires critical_mask")
    else:
        validate_critical_mask(critical_mask, occupancy_mask)
    logits, targets = logits.float(), targets.float()
    phase_weights = phase_mask.to(dtype=logits.dtype).unsqueeze(1)
    squared = (logits[:, :4].tanh() - targets[:, :4]).square() * phase_weights
    denominator = phase_weights.sum().clamp_min(1)
    x = squared[:, :2].sum() / (2 * denominator)
    y = squared[:, 2:].sum() / (2 * denominator)
    phase = (x + y) / 2
    weights = occupancy_mask.to(dtype=logits.dtype)
    bce = F.binary_cross_entropy_with_logits(logits[:, 4], targets[:, 4], reduction="none")
    if occupancy_objective == 'balanced_bce':
        noncritical = occupancy_mask.bool() & ~critical_mask
        occupancy = balanced_boundary_loss((bce * critical_mask).sum(), critical_mask.sum(),
                                           (bce * noncritical).sum(), noncritical.sum())
    else:
        occupancy = (bce * weights).sum() / weights.sum().clamp_min(1)
    boundary = balanced_boundary_loss(*boundary_regions(logits, targets, occupancy_mask))
    return PhaseLoss(phase + occupancy_weight * occupancy + boundary_weight * boundary,
                     phase, occupancy, boundary, x, y)
