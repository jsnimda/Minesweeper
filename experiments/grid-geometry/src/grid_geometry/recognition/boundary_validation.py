"""Structural acceptance of a boundary-consensus rectangle."""
from dataclasses import dataclass

import numpy as np

from .boundary_consensus import BoundaryConsensusResult


@dataclass(frozen=True)
class BoundaryGeometrySettings:
    """Acceptance without global occupancy or coverage measurements."""
    max_total_disagreement: int = 0

    def __post_init__(self):
        if type(self.max_total_disagreement) is not int or self.max_total_disagreement < 0:
            raise ValueError("max_total_disagreement must be a nonnegative integer")


@dataclass(frozen=True)
class BoundaryValidationResult:
    consensus: BoundaryConsensusResult
    accepted: bool
    reasons: tuple[str, ...]


def validate_boundary_geometry(
    consensus: BoundaryConsensusResult,
    *,
    settings=BoundaryGeometrySettings(),
) -> BoundaryValidationResult:
    """Accept resolved, agreeing geometry without requiring dense occupancy.

    Lattice reliability is established upstream. The candidate need not have
    complete spatial coverage.
    """
    if not isinstance(consensus, BoundaryConsensusResult) or not isinstance(settings, BoundaryGeometrySettings):
        raise ValueError("expected boundary consensus and geometry settings")
    if consensus.rectangle is None or consensus.reasons:
        return BoundaryValidationResult(consensus, False, consensus.reasons or ("missing_rectangle",))
    rectangle = consensus.rectangle
    physical = np.asarray(rectangle.physical_box, dtype=float)
    if (rectangle.columns <= 0 or rectangle.rows <= 0
            or physical.shape != (4,) or not np.isfinite(physical).all()
            or np.any(physical[2:] <= physical[:2])):
        return BoundaryValidationResult(consensus, False, ("invalid_rectangle",))
    disagreement = consensus.total_disagreement
    if disagreement is None:
        reasons = ("unresolved_boundary_consensus",)
    elif disagreement > settings.max_total_disagreement:
        reasons = ("boundary_disagreement",)
    else:
        reasons = ()
    return BoundaryValidationResult(consensus, not reasons, reasons)
