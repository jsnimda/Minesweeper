"""Source-coordinate lattice fitting from compact boundary-search observations."""
from dataclasses import dataclass

import numpy as np

from .boundary_search import BoundarySearchResult
from .global_phase import GlobalPhaseResult, PhaseObservation, estimate_global_phase_lattice
from .phase_evidence import PhaseProjection, compact_from_fields
from .lattice_consensus import LatticeConsensus


@dataclass(frozen=True)
class BoundaryLatticeEvidence:
    observations: tuple[PhaseObservation, ...]
    lattice: LatticeConsensus | None
    timings_ms: dict | None = None
    global_phase: GlobalPhaseResult | None = None


def estimate_compact_boundary_lattice(search: BoundarySearchResult) -> BoundaryLatticeEvidence:
    """Fit one source lattice from compact signals; retain observation indices."""
    observations = []
    for observation in search.observations:
        tile = observation.prepared
        if observation.compact_prediction is not None:
            phase = observation.compact_prediction.phase
        elif observation.full_fields is not None:
            phase = compact_from_fields(observation.full_fields, tile.known_mask).phase
        else:
            # Empty observations retain their index and reference raster but
            # cannot vote.
            width, height = tile.image.size
            phase = PhaseProjection(
                x=np.zeros(width, dtype=np.complex64),
                x_support=np.zeros(width, dtype=np.float32),
                y=np.zeros(height, dtype=np.complex64),
                y_support=np.zeros(height, dtype=np.float32),
            )
        observations.append(PhaseObservation.from_prepared(phase, tile))
    result = estimate_global_phase_lattice(observations)
    return BoundaryLatticeEvidence(tuple(observations), result.lattice, result.timings_ms, result)
