"""Compact, mask-aware phase evidence from activated batched predictions.

Keep the original input-canvas coordinates: sample i is at i + 0.5.
Unknown or unsupported samples have zero support. Alignment into a shared
raster is a separate operation and uses each prepared tile's transform.
"""
from dataclasses import dataclass
import math

import numpy as np
import torch

from ..representation import CHANNEL_COUNT
from .boundary_projection import boundary_projections_to_cpu, project_boundary_batch
from .occupancy_evidence import occupancy_movement_statistics


@dataclass(frozen=True)
class PhaseProjection:
    x: np.ndarray
    x_support: np.ndarray
    y: np.ndarray
    y_support: np.ndarray


@dataclass(frozen=True)
class CompactPrediction:
    phase: PhaseProjection
    occupancy: np.ndarray | None  # Optional dense reference evidence; absent in active recognition.
    boundaries: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # Left, right, top, bottom.
    occupancy_statistics: np.ndarray  # Whole, left, right, top, bottom.


def project_phase_batch(fields, known_masks, *, occupancy_threshold=0.5):
    """Return packed real-valued X and Y projections on the input device.

    Inputs are finite activated (B, 9, H, W) fields and boolean (B, H, W)
    known masks on the same device. The outputs have shapes (B, 3, W) and
    (B, 3, H), with rows real, imaginary and support. This uses the same
    occupancy and magnitude weighting as decoder.directional_signal, without
    needing complex tensor operations on the accelerator or a host sync.
    """
    if (fields.ndim != 4 or fields.shape[1] != CHANNEL_COUNT
            or min(fields.shape) < 1 or not fields.is_floating_point()):
        raise ValueError("expected floating fields of shape (B, 9, H, W)")
    if (known_masks.shape != (fields.shape[0], *fields.shape[2:])
            or known_masks.dtype != torch.bool or known_masks.device != fields.device):
        raise ValueError("expected matching boolean known masks on the fields device")
    if not math.isfinite(occupancy_threshold) or not 0 <= occupancy_threshold <= 1:
        raise ValueError("invalid occupancy threshold")

    # Match the existing float32 NumPy projection, even for lower precision
    # model outputs. Do not materialize any dense complex arrays.
    values = fields[:, :5].float()
    occupancy = values[:, 4]
    occupancy = torch.where(known_masks & (occupancy >= occupancy_threshold), occupancy, 0.0)
    projections = []
    for first, dimension in ((0, 1), (2, 2)):
        real = values[:, first]
        imaginary = values[:, first + 1]
        magnitude = torch.sqrt(real.square() + imaginary.square())
        weights = occupancy * magnitude
        support = weights.sum(dim=dimension)
        denominator = support.clamp_min(1e-12)
        projected_real = (real * weights).sum(dim=dimension) / denominator
        projected_imaginary = (imaginary * weights).sum(dim=dimension) / denominator
        projections.append(torch.stack((projected_real, projected_imaginary, support), dim=1))
    return projections[0], projections[1]


def phase_projections_to_cpu(x, y):
    """Transfer only compact phase vectors, preserving batch order and zeros."""
    if (x.ndim != 3 or y.ndim != 3 or x.shape[1] != 3 or y.shape[1] != 3
            or x.shape[0] != y.shape[0]):
        raise ValueError("expected matching packed phase projection batches")
    x = x.detach().cpu().numpy()
    y = y.detach().cpu().numpy()
    return tuple(
        PhaseProjection(
            x=x_values[0] + 1j * x_values[1],
            x_support=x_values[2],
            y=y_values[0] + 1j * y_values[1],
            y_support=y_values[2],
        )
        for x_values, y_values in zip(x, y)
    )


def validate_compact_prediction(prediction, shape):
    """Check compact evidence at the model-canvas boundary."""
    if not isinstance(prediction, CompactPrediction):
        raise ValueError("expected CompactPrediction")
    height, width = shape
    phase = prediction.phase
    if (not isinstance(phase, PhaseProjection)
            or np.shape(phase.x) != (width,) or np.shape(phase.x_support) != (width,)
            or np.shape(phase.y) != (height,) or np.shape(phase.y_support) != (height,)):
        raise ValueError("phase projection must match the model canvas")
    if prediction.occupancy is not None:
        values = np.asarray(prediction.occupancy)
        if (values.shape != (height, width)
                or not np.isfinite(values).all() or np.any(values < 0) or np.any(values > 1)):
            raise ValueError("expected a finite occupancy map matching the model canvas")
    statistics = np.asarray(prediction.occupancy_statistics)
    if (statistics.shape != (5,) or not np.isfinite(statistics).all()
            or np.any(statistics < 0) or np.any(statistics > 1)):
        raise ValueError("expected five finite occupancy movement statistics in [0, 1]")
    if len(prediction.boundaries) != 4:
        raise ValueError("expected four boundary projections")
    for projection, length, extent in zip(
        prediction.boundaries, (width, width, height, height), (height, height, width, width),
    ):
        packed = np.asarray(projection)
        if packed.shape != (3, length) or not np.isfinite(packed).all():
            raise ValueError("boundary projection must match the model canvas")
        response, observed, support = packed
        if (np.any(packed < 0) or np.any(observed > extent) or np.any(support > observed)
                or np.any(response > observed) or np.any(observed != np.floor(observed))
                or np.any(support != np.floor(support))):
            raise ValueError("invalid boundary projection response or counts")
    return prediction


def compact_from_fields(fields, known_mask, *, projection=None):
    """Adapt a dense CPU callback without retaining any dense prediction maps."""
    from .decoder import _fields

    values = _fields(fields)
    if values.shape[1:] != known_mask.shape:
        raise ValueError("prediction shape must match model canvas")
    with torch.inference_mode():
        tensor = torch.tensor(values[None])
        mask = torch.tensor(known_mask[None])
        if projection is None:
            (projection,) = phase_projections_to_cpu(*project_phase_batch(tensor, mask))
        (boundaries,) = boundary_projections_to_cpu(*project_boundary_batch(tensor, mask))
    return CompactPrediction(
        phase=projection,
        occupancy=None,
        boundaries=boundaries,
        occupancy_statistics=occupancy_movement_statistics(values[4], known_mask),
    )
