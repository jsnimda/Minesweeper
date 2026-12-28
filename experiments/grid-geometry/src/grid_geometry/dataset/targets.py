"""Dense phase, pixel coverage, and physical boundary targets."""
from dataclasses import dataclass
import math

import numpy as np

from ..representation import CHANNEL_COUNT

INTERPOLATION_RADII = {
    "nearest": 0.0,
    "bilinear": 1.0,
    "bicubic": 2.0,
    "lanczos": 3.0,
    # Conservative margin for bilinear neighbors across two adjacent mip levels.
    "mipmap": 3.0,
}


def interpolation_support(method, scale):
    if method not in INTERPOLATION_RADII:
        raise ValueError("unsupported observation interpolation")
    return INTERPOLATION_RADII[method] * max(1.0, 1.0 / scale)


@dataclass(frozen=True)
class PhaseGeometry:
    """Unclipped board geometry in the coordinate system of the sample.

    The visible box describes the original board extent, not the crop. Coordinates
    may lie outside the image. Lattice origin and visible sides can differ.
    """
    origin_x: float
    origin_y: float
    pitch_x: float
    pitch_y: float
    visible_box: tuple[float, float, float, float]

    def __post_init__(self):
        values = (self.origin_x, self.origin_y, self.pitch_x, self.pitch_y, *self.visible_box)
        if not all(math.isfinite(v) for v in values):
            raise ValueError("geometry must be finite")
        left, top, right, bottom = self.visible_box
        if self.pitch_x <= 0 or self.pitch_y <= 0 or left >= right or top >= bottom:
            raise ValueError("invalid pitches or visible box")

    def transformed(self, scale_x: float, scale_y: float, offset_x: float, offset_y: float):
        if not all(math.isfinite(v) for v in (scale_x, scale_y, offset_x, offset_y)) or min(scale_x, scale_y) <= 0:
            raise ValueError("transform must have positive finite scales")
        left, top, right, bottom = self.visible_box
        return PhaseGeometry(self.origin_x * scale_x + offset_x, self.origin_y * scale_y + offset_y,
                             self.pitch_x * scale_x, self.pitch_y * scale_y,
                             (left * scale_x + offset_x, top * scale_y + offset_y,
                              right * scale_x + offset_x, bottom * scale_y + offset_y))


def validate_boundary_parameters(boundary_width_ratio, boundary_min_width):
    for name, value in (("boundary_width_ratio", boundary_width_ratio),
                        ("boundary_min_width", boundary_min_width)):
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def validate_known_box(size, metadata):
    """Validate and return the known rectangle without allocating a mask."""
    width, height = size
    box = metadata.get("known_box")
    if (not isinstance(box, (list, tuple)) or len(box) != 4
            or any(type(v) is not int for v in box)):
        raise ValueError("known_box must contain four integer coordinates")
    left, top, right, bottom = box
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("known_box must be nonempty and inside the canvas")
    fraction = metadata.get("known_pixel_fraction")
    expected = (right - left) * (bottom - top) / (width * height)
    if (type(fraction) not in (int, float) or not math.isfinite(fraction)
            or not math.isclose(fraction, expected, rel_tol=0, abs_tol=1e-12)):
        raise ValueError("known_pixel_fraction disagrees with known_box")
    if "known_mask" in metadata:
        raise ValueError("dense known_mask metadata is not supported")
    return left, top, right, bottom


def known_mask_from_metadata(size, metadata):
    """Validate and reconstruct a nonempty known rectangle on the model canvas."""
    width, height = size
    left, top, right, bottom = validate_known_box(size, metadata)
    known = np.zeros((height, width), dtype=bool)
    known[top:bottom, left:right] = True
    return known


# Artifact metadata can refer to this identifier when the mask is used.
CRITICAL_REGION_DEFINITION = "observable_physical_sides_one_pitch_v1"


def critical_occupancy_mask(size, geometry, known_mask, observed_box=None):
    """Return known pixel centers within one pitch of observable board sides.

    Side visibility and tangential coverage follow the boundary target contract;
    a crop edge is never treated as a physical side.
    """
    width, height = size
    known = np.asarray(known_mask, dtype=bool)
    if known.shape != (height, width):
        raise ValueError("known_mask shape must match image")
    result = np.zeros_like(known)
    if geometry is None:
        return result
    if observed_box is None:
        observed_box = (0., 0., float(width), float(height))
    if len(observed_box) != 4 or not all(math.isfinite(v) for v in observed_box):
        raise ValueError("observed_box must contain four finite coordinates")
    ol, ot, ore, ob = observed_box
    if ol > ore or ot > ob:
        raise ValueError("invalid observed_box")
    x = np.arange(width, dtype=np.float64) + .5
    y = np.arange(height, dtype=np.float64) + .5
    left, top, right, bottom = geometry.visible_box
    observed = ((x[None, :] >= ol) & (x[None, :] < ore) &
                (y[:, None] >= ot) & (y[:, None] < ob))
    for vertical, side, pitch in ((True, left, geometry.pitch_x),
                                  (True, right, geometry.pitch_x),
                                  (False, top, geometry.pitch_y),
                                  (False, bottom, geometry.pitch_y)):
        lower, upper = (ol, ore) if vertical else (ot, ob)
        if not lower <= side < upper:
            continue
        positions = x if vertical else y
        index = min(len(positions) - 1, max(0, math.floor(side)))
        side_known = known[:, index] if vertical else known[index, :]
        segment = ((y >= top) & (y <= bottom)) if vertical else ((x >= left) & (x <= right))
        strip = np.abs(positions - side) <= pitch
        result |= (segment & side_known)[:, None] & strip[None, :] if vertical else strip[:, None] & (segment & side_known)[None, :]
    return result & known & observed


def sample_fractions(size, geometry, known_box=None):
    """Measure supervised coverage as a fraction of the entire model canvas.

    Occupancy is the sum of pixel coverage over known pixels divided by canvas
    area. Phase/grid coverage is the number of known inside-grid pixel centers
    divided by canvas area. Negative samples have no phase/grid coverage value.
    """
    width, height = size
    if geometry is None:
        return {"grid_coverage_fraction": None, "phase_supervision_fraction": None,
                "grid_occupancy_fraction": 0.0}
    kl, kt, kr, kb = known_box if known_box is not None else (0, 0, width, height)
    left, top, right, bottom = geometry.visible_box
    x = np.arange(kl, kr, dtype=np.float64)
    y = np.arange(kt, kb, dtype=np.float64)
    cx = np.maximum(0., np.minimum(x + 1., right) - np.maximum(x, left))
    cy = np.maximum(0., np.minimum(y + 1., bottom) - np.maximum(y, top))
    count_x = ((x + .5 >= left) & (x + .5 <= right)).sum()
    count_y = ((y + .5 >= top) & (y + .5 <= bottom)).sum()
    coverage = float(count_x * count_y / (width * height))
    return {"grid_coverage_fraction": coverage, "phase_supervision_fraction": coverage,
            "grid_occupancy_fraction": float(cx.sum() * cy.sum() / (width * height))}


def phase_targets(size: tuple[int, int], geometry: PhaseGeometry | None, *,
                  boundary_width_ratio: float = .25, boundary_min_width: float = 2.,
                  known_mask=None, visible_mask=None, observed_box=None):
    """Return nine targets, phase mask, and shared known occupancy/boundary mask.

    known_mask excludes unknown pixels; visible_mask further restricts phase.
    observed_box restricts which physical boundary sides can be observed.
    """
    width, height = size
    if type(width) is not int or type(height) is not int or min(width, height) <= 0:
        raise ValueError("size must contain positive integers")
    validate_boundary_parameters(boundary_width_ratio, boundary_min_width)
    shape = (height, width)
    def mask(value, name):
        result = np.ones(shape, dtype=bool) if value is None else np.asarray(value, dtype=bool)
        if result.shape != shape:
            raise ValueError(f"{name} shape must match image")
        return result
    known = mask(known_mask, "known_mask")
    visible = mask(visible_mask, "visible_mask")
    if observed_box is None:
        observed_box = (0., 0., float(width), float(height))
    if len(observed_box) != 4 or not all(math.isfinite(v) for v in observed_box):
        raise ValueError("observed_box must contain four finite coordinates")
    ol, ot, ore, ob = observed_box
    if ol > ore or ot > ob:
        raise ValueError("invalid observed_box")
    targets = np.zeros((CHANNEL_COUNT, height, width), dtype=np.float32)
    if geometry is None:
        return targets, np.zeros(shape, dtype=bool), known
    x = np.arange(width, dtype=np.float64) + .5
    y = np.arange(height, dtype=np.float64) + .5
    theta_x = (2 * np.pi / geometry.pitch_x) * (x.astype(np.float32) - geometry.origin_x)
    theta_y = (2 * np.pi / geometry.pitch_y) * (y.astype(np.float32) - geometry.origin_y)
    targets[0], targets[1] = np.cos(theta_x)[None, :], np.sin(theta_x)[None, :]
    targets[2], targets[3] = np.cos(theta_y)[:, None], np.sin(theta_y)[:, None]
    left, top, right, bottom = geometry.visible_box
    px, py = x - .5, y - .5
    cx = np.maximum(0., np.minimum(px + 1., right) - np.maximum(px, left))
    cy = np.maximum(0., np.minimum(py + 1., bottom) - np.maximum(py, top))
    targets[4] = cy[:, None] * cx[None, :]
    inside = ((x[None, :] >= left) & (x[None, :] <= right) &
              (y[:, None] >= top) & (y[:, None] <= bottom))
    observed = ((x[None, :] >= ol) & (x[None, :] < ore) &
                (y[:, None] >= ot) & (y[:, None] < ob) & known)
    for channel, side, pitch in ((5, left, geometry.pitch_x), (6, right, geometry.pitch_x),
                                  (7, top, geometry.pitch_y), (8, bottom, geometry.pitch_y)):
        vertical = channel < 7
        lower, upper = (ol, ore) if vertical else (ot, ob)
        if not lower <= side < upper:
            continue
        sigma = max(boundary_min_width, boundary_width_ratio * pitch) / math.sqrt(8 * math.log(2))
        positions = x if vertical else y
        distance = np.abs(positions - side)
        gaussian = np.where(distance <= 3 * sigma, np.exp(-.5 * (distance / sigma) ** 2), 0.)
        segment = ((y >= top) & (y <= bottom)) if vertical else ((x >= left) & (x <= right))
        # A side is observable only where its nearest in-image pixel is known.
        index = min(len(positions) - 1, max(0, math.floor(side)))
        side_known = known[:, index] if vertical else known[index, :]
        values = segment & side_known
        targets[channel] = (values[:, None] * gaussian[None, :] if vertical
                            else gaussian[:, None] * values[None, :]) * observed
    return targets, known & visible & inside, known
