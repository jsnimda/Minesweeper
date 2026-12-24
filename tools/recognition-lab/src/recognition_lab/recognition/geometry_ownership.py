"""Transfer compact inference evidence to read-only application ownership."""
from types import MappingProxyType

import numpy as np


def lock_mapping(owner, name):
    mapping = getattr(owner, name, None)
    if mapping is not None and not isinstance(mapping, MappingProxyType):
        object.__setattr__(owner, name, MappingProxyType(dict(mapping)))


def lock_arrays(*arrays):
    for array in arrays:
        if isinstance(array, np.ndarray):
            array.setflags(write=False)


def seal_compact(result):
    """Seal mutable leaves of the boundary-first decoder's result.

    The decoder's structural dataclasses are frozen. Prepared Pillow images
    transfer with their tiles. Consumers borrow them for reading and must copy
    before editing or closing them, as Pillow has no immutable image type.
    """
    from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
    from grid_geometry.recognition.phase_evidence import CompactPrediction

    candidate = result.candidate_geometry
    if candidate is not None:
        lock_arrays(candidate.x_edges, candidate.y_edges)

    def phase(projection):
        lock_arrays(projection.x, projection.x_support, projection.y, projection.y_support)

    def prediction(value):
        if isinstance(value, CompactPrediction):
            phase(value.phase)
            lock_arrays(*value.boundaries, value.occupancy_statistics)

    def tile(value):
        lock_arrays(value.known_mask)
        value.image.readonly = 1

    # Lightweight clients may supply candidate-only results.
    if not isinstance(result, BoundaryAdaptiveResult):
        return
    for trial in result.search.trials:
        tile(trial.prepared)
        prediction(trial.observation.compact_prediction)
    if result.plan is not None:
        for prepared in result.plan.prepared.tiles:
            tile(prepared)
    if result.boundary_search is not None:
        for observation in result.boundary_search.observations:
            tile(observation.prepared)
            prediction(observation.compact_prediction)
    lock_mapping(result, 'decoding_timings_ms')
    if result.validation is not None:
        lock_mapping(result.validation.consensus, 'sides')
    evidence = result.lattice_evidence
    if evidence is not None:
        lock_mapping(evidence, 'timings_ms')
        for observation in getattr(evidence, 'observations', ()):
            phase(observation.projection)
        if evidence.global_phase is not None:
            lock_mapping(evidence.global_phase, 'timings_ms')
            for signal in evidence.global_phase.signals or ():
                lock_arrays(signal.signal, signal.support)
