"""Compact occupancy statistics for directional boundary search."""
import math

import numpy as np
import torch

from ..representation import CHANNEL_COUNT
from .observation_planning import known_rectangle


CLOSE_EDGE = 0.10
MOVEMENT_SIDES = ("left", "right", "top", "bottom")


def occupancy_movement_statistics(occupancy, known_mask):
    """Reference means: whole, left, right, top, bottom of the known rectangle.

    Empty known regions have zero statistics, but must not request movement.
    Preserve the original NumPy crop/mean semantics for dense CPU callers.
    """
    if occupancy.shape != known_mask.shape:
        raise ValueError("occupancy must match the known mask")
    box = known_rectangle(known_mask)
    if box is None:
        return np.zeros(5, dtype=np.float32)
    x0, y0, x1, y1 = box
    values = occupancy[y0:y1, x0:x1]
    width = max(1, math.ceil(CLOSE_EDGE * values.shape[1]))
    height = max(1, math.ceil(CLOSE_EDGE * values.shape[0]))
    return np.array((
        values.mean(),
        values[:, :width].mean(),
        values[:, -width:].mean(),
        values[:height].mean(),
        values[-height:].mean(),
    ), dtype=np.float32)


def project_occupancy_batch(fields, known_masks):
    """Return (B, 5) movement means on the inference device.

    Inputs are finite activated fields and rectangular boolean known masks
    (as produced by observation planning). Empty masks return zeros. Sum
    masked occupancy along each axis once, then reduce the two end strips
    of each projected axis. No dense host output or per-tile device sync.
    """
    if (fields.ndim != 4 or fields.shape[1] != CHANNEL_COUNT
            or min(fields.shape) < 1 or not fields.is_floating_point()):
        raise ValueError("expected floating fields of shape (B, 9, H, W)")
    if (known_masks.shape != (fields.shape[0], *fields.shape[2:])
            or known_masks.dtype != torch.bool or known_masks.device != fields.device):
        raise ValueError("expected matching boolean known masks on the fields device")
    values = torch.where(known_masks, fields[:, 4].float(), 0.0)
    columns = known_masks.sum(dim=1, dtype=torch.float32)
    rows = known_masks.sum(dim=2, dtype=torch.float32)
    x_mass = values.sum(dim=1)
    y_mass = values.sum(dim=2)
    whole = x_mass.sum(dim=1) / columns.sum(dim=1).clamp_min(1)

    def strip_means(mass, counts):
        present = counts > 0
        ranks = present.cumsum(dim=1, dtype=torch.float32)
        extent = ranks[:, -1:]
        width = (CLOSE_EDGE * extent).ceil().clamp_min(1)
        means = []
        for selected in (present & (ranks <= width), present & (ranks > extent - width)):
            numerator = torch.where(selected, mass, 0.0).sum(dim=1)
            denominator = torch.where(selected, counts, 0.0).sum(dim=1).clamp_min(1)
            means.append(numerator / denominator)
        return means

    left, right = strip_means(x_mass, columns)
    top, bottom = strip_means(y_mass, rows)
    return torch.stack((whole, left, right, top, bottom), dim=1)
