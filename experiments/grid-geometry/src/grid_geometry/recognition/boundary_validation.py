"""Validate one boundary-consensus rectangle against fused occupancy.

The fused raster and candidate use different coordinate systems: the caller
must supply the source-coordinate extent of the entire raster. Unknown
pixels carry no occupancy evidence. No rectangle search is performed.
"""
from dataclasses import dataclass
import math

import numpy as np

from .boundary_consensus import BoundaryConsensusResult


@dataclass(frozen=True)
class BoundaryAcceptanceSettings:
    """Provisional thresholds, not calibrated probabilities."""
    max_total_disagreement: int = 0
    min_interior_occupancy: float = 0.70
    min_explained_fraction: float = 0.90
    min_coverage: float = 1.0

    def __post_init__(self):
        if type(self.max_total_disagreement) is not int or self.max_total_disagreement < 0:
            raise ValueError("max_total_disagreement must be a nonnegative integer")
        for name in ("min_interior_occupancy", "min_explained_fraction", "min_coverage"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1:
                raise ValueError(f"{name} must be finite and in (0, 1]")


@dataclass(frozen=True)
class BoundaryGeometrySettings:
    """Acceptance without global occupancy or coverage measurements."""
    max_total_disagreement: int = 0

    def __post_init__(self):
        if type(self.max_total_disagreement) is not int or self.max_total_disagreement < 0:
            raise ValueError("max_total_disagreement must be a nonnegative integer")


@dataclass(frozen=True)
class BoundaryOccupancy:
    rectangle_area: float
    observed_area: float
    interior_mass: float
    total_mass: float

    @property
    def interior_confidence(self):
        return self.interior_mass / self.rectangle_area

    @property
    def explained_fraction(self):
        return self.interior_mass / self.total_mass if self.total_mass > 0 else None

    @property
    def coverage(self):
        return self.observed_area / self.rectangle_area


@dataclass(frozen=True)
class BoundaryValidationResult:
    consensus: BoundaryConsensusResult
    occupancy: BoundaryOccupancy | None
    accepted: bool
    reasons: tuple[str, ...]


def _box(box):
    values = np.asarray(box, dtype=float)
    if (values.shape != (4,) or not np.isfinite(values).all()
            or values[0] >= values[2] or values[1] >= values[3]):
        raise ValueError("expected a finite positive-area xyxy box")
    return values


def _axis_weights(start, end, length):
    """Fraction of each intersecting raster pixel covered by the interval."""
    first = max(0, min(length, math.floor(start)))
    last = max(0, min(length, math.ceil(end)))
    indices = np.arange(first, last, dtype=float)
    weights = np.maximum(0.0, np.minimum(indices + 1, end) - np.maximum(indices, start))
    return slice(first, last), weights


def measure_boundary_occupancy(occupancy, weights, *, source_box, rectangle_box):
    """Measure the physical rectangle with fractional pixel-area integration.

    ``occupancy`` and ``weights`` are the aligned outputs of occupancy fusion
    (only the occupancy channel is needed). Positive weights indicate known
    pixels; their magnitudes do not multiply area or probability again.
    ``source_box`` is the source xyxy extent corresponding to the *entire*
    raster, including unknown pixels. Its scales may differ along x and y.
    ``rectangle_box`` is the continuous physical board box in the same source
    coordinates. Areas and probability masses are in source pixel squared
    units. The denominator includes any part of the rectangle outside the
    raster. The explained fraction uses all known occupancy in the supplied
    raster, which must cover the relevant board search region.
    """
    values = np.asarray(occupancy)
    weights = np.asarray(weights)
    if values.ndim != 2 or not values.size or weights.shape != values.shape:
        raise ValueError("occupancy and fusion weights must be matching nonempty 2D arrays")
    if not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("fusion weights must be finite and nonnegative")
    known = weights > 0
    # Masked reductions avoid gathering a second dense occupancy raster.
    minimum = np.min(values, where=known, initial=1.0)
    maximum = np.max(values, where=known, initial=0.0)
    if not np.isfinite(minimum) or not np.isfinite(maximum) or minimum < 0 or maximum > 1:
        raise ValueError("known occupancy must contain finite probabilities")
    source = _box(source_box)
    rectangle = _box(rectangle_box)
    h, w = values.shape
    scale = np.array((w, h)) / (source[2:] - source[:2])
    raster_box = (rectangle - np.tile(source[:2], 2)) * np.tile(scale, 2)
    area = float(np.prod(rectangle[2:] - rectangle[:2]))
    pixel_area = float(1.0 / np.prod(scale))
    if not np.isfinite(raster_box).all() or not math.isfinite(area) or not math.isfinite(pixel_area) or min(area, pixel_area) <= 0:
        raise ValueError("box transform or area is not representable")
    xs, wx = _axis_weights(raster_box[0], raster_box[2], w)
    ys, wy = _axis_weights(raster_box[1], raster_box[3], h)
    local_known = known[ys, xs]
    fractions = wy[:, None] * wx[None, :]
    observed_area = float(np.sum(fractions, where=local_known, dtype=np.float64)) * pixel_area
    np.multiply(fractions, values[ys, xs], out=fractions, where=local_known)
    mass = float(np.sum(fractions, where=local_known, dtype=np.float64)) * pixel_area
    total = float(np.sum(values, where=known, dtype=np.float64)) * pixel_area
    # Clamp only numerical roundoff from continuous coordinate transforms.
    observed_area = min(area, observed_area)
    mass = min(observed_area, total, mass)
    return BoundaryOccupancy(area, observed_area, mass, total)


def validate_boundary_rectangle(
    consensus: BoundaryConsensusResult,
    occupancy,
    weights,
    *,
    source_box,
    settings=BoundaryAcceptanceSettings(),
) -> BoundaryValidationResult:
    """Reject unresolved geometry or insufficient occupancy/agreement.

    A candidate remains available through ``consensus`` even if rejected.
    No occupancy map is needed when consensus failed. Coverage and confidence
    use the full physical rectangle, not just its observed intersection. An
    undefined explained fraction cannot pass acceptance. A failed individual
    search chain is not itself a rejection if the side has a unique mode.
    """
    if not isinstance(consensus, BoundaryConsensusResult) or not isinstance(settings, BoundaryAcceptanceSettings):
        raise ValueError("expected boundary consensus and acceptance settings")
    if consensus.rectangle is None or consensus.reasons:
        return BoundaryValidationResult(consensus, None, False, consensus.reasons or ("missing_rectangle",))
    rectangle = consensus.rectangle
    if rectangle.columns <= 0 or rectangle.rows <= 0:
        return BoundaryValidationResult(consensus, None, False, ("invalid_rectangle",))
    measurements = measure_boundary_occupancy(
        occupancy,
        weights,
        source_box=source_box,
        rectangle_box=rectangle.physical_box,
    )
    reasons = []
    disagreement = consensus.total_disagreement
    if disagreement is None:
        reasons.append("unresolved_boundary_consensus")
    elif disagreement > settings.max_total_disagreement:
        reasons.append("boundary_disagreement")
    # A small tolerance avoids rejecting exactly covered fractional boxes
    # solely due to floating point arithmetic.
    tolerance = 1e-9
    if measurements.coverage + tolerance < settings.min_coverage:
        reasons.append("insufficient_coverage")
    if measurements.interior_confidence + tolerance < settings.min_interior_occupancy:
        reasons.append("insufficient_interior_occupancy")
    explained = measurements.explained_fraction
    if explained is None or explained + tolerance < settings.min_explained_fraction:
        reasons.append("insufficient_explained_occupancy")
    return BoundaryValidationResult(consensus, measurements, not reasons, tuple(reasons))


def validate_boundary_geometry(
    consensus: BoundaryConsensusResult,
    *,
    settings=BoundaryGeometrySettings(),
) -> BoundaryValidationResult:
    """Accept resolved, agreeing geometry without requiring dense occupancy.

    Lattice reliability is established upstream. The candidate need not have
    complete spatial coverage. Occupancy measurements are explicitly absent.
    The occupancy-based validator above remains available as a reference.
    """
    if not isinstance(consensus, BoundaryConsensusResult) or not isinstance(settings, BoundaryGeometrySettings):
        raise ValueError("expected boundary consensus and geometry settings")
    if consensus.rectangle is None or consensus.reasons:
        return BoundaryValidationResult(consensus, None, False, consensus.reasons or ("missing_rectangle",))
    rectangle = consensus.rectangle
    physical = np.asarray(rectangle.physical_box, dtype=float)
    if (rectangle.columns <= 0 or rectangle.rows <= 0
            or physical.shape != (4,) or not np.isfinite(physical).all()
            or np.any(physical[2:] <= physical[:2])):
        return BoundaryValidationResult(consensus, None, False, ("invalid_rectangle",))
    disagreement = consensus.total_disagreement
    if disagreement is None:
        reasons = ("unresolved_boundary_consensus",)
    elif disagreement > settings.max_total_disagreement:
        reasons = ("boundary_disagreement",)
    else:
        reasons = ()
    return BoundaryValidationResult(consensus, None, not reasons, reasons)
