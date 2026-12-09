"""Direct directional boundary extraction and nearest-lattice snapping.

Coordinates are continuous image coordinates with half-integer pixel centers.
This module has no knowledge of tiles, occupancy, detection boxes or ground truth.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class BoundaryPeak:
    side: str
    physical_position: float
    response: float
    observed_pixels: int
    supporting_pixels: int


@dataclass(frozen=True)
class SnappedBoundary:
    physical_position: float
    lattice_index: int
    lattice_coordinate: float
    residual_cells: float


def extract_boundary_peak(
    boundary,
    side: str,
    *,
    known_mask=None,
    min_probability: float = 0.5,
    min_support_pixels: int = 2,
) -> BoundaryPeak | None:
    """Sum one activated boundary channel along its tangential axis.

    Unknown pixels contribute neither response nor support. A candidate must
    have at least ``min_support_pixels`` known pixels at or above
    ``min_probability``. These are provisional evidence floors, not calibrated
    acceptance criteria. Use the largest sum among supported positions; do not
    force an argmax on an absent boundary. Short visible sides are not diluted
    by dividing by the full image size.

    A two-pixel tied peak with identical known support is interpreted as a
    midpoint. Other exact ties are ambiguous and yield no measurement.
    Subpixel refinement uses a local parabola only when the neighboring
    projections have identical known support and a strict local maximum.
    Response and counts describe the winning sampled position (the lower
    position for a two-pixel tie), not the interpolated coordinate.
    """
    if side not in ("left", "right", "top", "bottom"):
        raise ValueError("unknown boundary side")
    if not math.isfinite(min_probability) or not 0 < min_probability <= 1:
        raise ValueError("min_probability must be in (0, 1]")
    if type(min_support_pixels) is not int or min_support_pixels < 1:
        raise ValueError("min_support_pixels must be a positive integer")
    values = np.asarray(boundary)
    if values.ndim != 2 or min(values.shape) < 1:
        raise ValueError("boundary must be a nonempty two-dimensional probability map")
    known = np.ones(values.shape, dtype=bool) if known_mask is None else np.asarray(known_mask)
    if known.dtype != np.bool_ or known.shape != values.shape:
        raise ValueError("known_mask must be boolean and match the boundary map")
    observed_values = values[known]
    if not np.isfinite(observed_values).all() or np.any(observed_values < 0) or np.any(observed_values > 1):
        raise ValueError("known boundary probabilities must be finite and in [0, 1]")

    # In this orientation, columns are possible physical coordinates and rows
    # run along the side. No per-pixel or per-lattice-cell Python search.
    if side in ("top", "bottom"):
        values = values.T
        known = known.T
    masked = np.where(known, values, 0)
    response = masked.sum(axis=0, dtype=np.float64)
    observed = known.sum(axis=0)
    support = (masked >= min_probability).sum(axis=0)
    return _peak_from_projection(response, observed, support, side, known, min_support_pixels)


def extract_projected_boundary_peak(projection, side, *, known_mask, min_support_pixels=2):
    """Extract a peak from response, known count and >=0.5 support vectors.

    The original mask remains necessary: equal counts do not imply identical
    tangential support for ties or subpixel interpolation.
    """
    if side not in ("left", "right", "top", "bottom"):
        raise ValueError("unknown boundary side")
    if type(min_support_pixels) is not int or min_support_pixels < 1:
        raise ValueError("min_support_pixels must be a positive integer")
    known = np.asarray(known_mask)
    if known.ndim != 2 or known.dtype != np.bool_ or min(known.shape) < 1:
        raise ValueError("known_mask must be a nonempty boolean map")
    if side in ("top", "bottom"):
        known = known.T
    values = np.asarray(projection)
    if values.shape != (3, known.shape[1]):
        raise ValueError("boundary projection must match the known mask")
    return _peak_from_projection(*values, side, known, min_support_pixels)


def _peak_from_projection(response, observed, support, side, known, min_support_pixels):
    eligible = support >= min_support_pixels
    if not eligible.any():
        return None
    best_response = response[eligible].max()
    winners = np.flatnonzero(eligible & (response == best_response))
    best = int(winners[0])
    coordinate = best + 0.5
    if len(winners) > 1:
        if (len(winners) != 2 or winners[1] != best + 1
                or not np.array_equal(known[:, best], known[:, best + 1])):
            return None
        coordinate += 0.5
    elif (0 < best < len(response) - 1
          and np.array_equal(known[:, best - 1], known[:, best])
          and np.array_equal(known[:, best], known[:, best + 1])):
        a, b, c = response[best - 1:best + 2]
        curvature = a - 2 * b + c
        if b > a and b > c and curvature < -1e-12:
            coordinate += float(np.clip(0.5 * (a - c) / curvature, -0.5, 0.5))

    return BoundaryPeak(
        side=side,
        physical_position=coordinate,
        response=float(response[best]),
        observed_pixels=int(observed[best]),
        supporting_pixels=int(support[best]),
    )


def snap_boundary(physical_position: float, *, origin: float, pitch: float) -> SnappedBoundary:
    """Snap to the nearest edge of a lattice in the same coordinate system.

    Indices are relative to ``origin``, including negative indices. Exact
    half-pitch ties choose the greater index, as in the existing decoder.
    Preserve the measured position and signed pitch-relative residual; no
    residual-based rejection or clipping is applied here.
    """
    if not all(math.isfinite(v) for v in (physical_position, origin, pitch)) or pitch <= 0:
        raise ValueError("position and origin must be finite and pitch must be positive and finite")
    physical_position = float(physical_position)
    origin, pitch = float(origin), float(pitch)
    relative = (physical_position - origin) / pitch
    if not math.isfinite(relative):
        raise ValueError("relative lattice position must be finite")
    index = math.floor(relative + 0.5)
    lattice_coordinate = origin + index * pitch
    return SnappedBoundary(
        physical_position=physical_position,
        lattice_index=index,
        lattice_coordinate=lattice_coordinate,
        residual_cells=(physical_position - lattice_coordinate) / pitch,
    )
