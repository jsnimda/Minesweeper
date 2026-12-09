"""Source-coordinate lattice consensus and occupancy evidence for boundary search.

Fit compact global phase evidence, or use the existing local decoder for
standalone dense callers. Neither path requires re-inference.
Align only occupancy, at the initial planning raster's actual scale. Retry
crops can have different actual x/y scales and fractional raster offsets.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .boundary_search import BoundarySearchResult
from .global_phase import GlobalPhaseResult, PhaseObservation, estimate_global_phase_lattice
from .phase_evidence import PhaseProjection, compact_from_fields
from .observation_planning import known_rectangle, observation_from_prepared
from .lattice_consensus import LatticeConsensus
from .tiles import TileObservation, consensus


@dataclass(frozen=True)
class BoundaryLatticeEvidence:
    observations: tuple[TileObservation | PhaseObservation, ...]
    lattice: LatticeConsensus | None
    timings_ms: dict | None = None
    global_phase: GlobalPhaseResult | None = None


@dataclass(frozen=True)
class BoundaryOccupancyEvidence:
    occupancy: np.ndarray
    weights: np.ndarray
    source_box: tuple[float, float, float, float]


def estimate_boundary_lattice(search: BoundarySearchResult) -> BoundaryLatticeEvidence:
    """Decode each unique initial or retry observation once, in input units.

    The existing consensus receives the individual crop transforms. Its
    result is in source units, with inlier/rejected indices referring to
    search.observations. Empty or invalid local observations do not vote.
    Preserve the original local observations for inspection; do not resize
    phase fields or substitute the preliminary lattice on failure.
    """
    if not isinstance(search, BoundarySearchResult):
        raise ValueError("expected BoundarySearchResult")
    started = perf_counter()
    timings = {}
    observations = []
    transforms = []
    for observation in search.observations:
        tile = observation.prepared
        if observation.full_fields is None:
            local = TileObservation((0, 0, 0, 0), None, False, ("no prediction",))
        else:
            local = observation_from_prepared(
                tile,
                observation.full_fields,
                input_array=observation.input_array,
                input_representation=observation.input_representation,
                interpolate_frequency=True,
            )
        if local.decoding is not None:
            for key, value in local.decoding.timings_ms.items():
                name = f"local_decode_{key}"
                timings[name] = timings.get(name, 0.0) + value
        observations.append(local)
        transforms.append((
            *tile.requested_box[:2],
            tile.crop_transform.scale_x,
            tile.crop_transform.scale_y,
        ))
    decoded = perf_counter()
    lattice = consensus(observations, source_transforms=transforms) if observations else None
    timings["local_observations"] = (decoded - started) * 1000
    timings["lattice_consensus"] = (perf_counter() - decoded) * 1000
    return BoundaryLatticeEvidence(tuple(observations), lattice, timings)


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
            # cannot vote. Coverage-only tiles are appended after this fit.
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


def _taper(positions, size):
    return np.minimum(1.0, np.minimum(positions + 1, size - positions) / 32.0)


def _sample_axis(first, last, start, end, size):
    # Reference pixel centers -> indices of known input pixel centers.
    # Clamp to the first/last known center (never sample unknown padding).
    positions = (np.arange(first, last, dtype=np.float64) + 0.5 - start) * size / (end - start) - 0.5
    positions = np.clip(positions, 0.0, size - 1)
    lower = np.floor(positions).astype(np.intp)
    upper = np.minimum(lower + 1, size - 1)
    fraction = positions - lower
    # Same positive, 32-input-pixel taper as existing occupancy fusion,
    # linearly evaluated at the resampling positions.
    taper = _taper(positions, size)
    return lower, upper, fraction, taper


def fuse_boundary_occupancy(search: BoundarySearchResult) -> BoundaryOccupancyEvidence | None:
    """Blend occupancy in the first initial tile's continuous raster coordinates.

    Extend the raster to the union of all predicted known rectangles, not
    just the original detection crop. Use each tile's actual transform for
    alignment. A reference pixel is known when its center lies in at least
    one known input rectangle; bilinear interpolation uses only that known
    rectangle. This is rasterized (not exact continuous-union) coverage.
    Overlapping observations contribute a weighted average, not extra area.
    Unknown reference pixels have zero weight and NaN occupancy. Only one
    channel is fused; memory scales with the enclosing raster, not the full
    resolution screenshot. Return None when no predicted known area exists.
    """
    if not isinstance(search, BoundarySearchResult):
        raise ValueError("expected BoundarySearchResult")
    if not search.observations:
        return None
    if not search.initial_indices or not 0 <= search.initial_indices[0] < len(search.observations):
        raise ValueError("missing initial raster reference")
    reference = search.observations[search.initial_indices[0]].prepared
    parts = []
    for observation in search.observations:
        if not observation.predicted:
            continue
        tile = observation.prepared
        box = known_rectangle(tile.known_mask)
        if box is None:
            continue
        x0, y0, x1, y1 = box
        if observation.occupancy is None:
            raise ValueError("occupancy fusion requires dense reference predictions")
        values = np.asarray(observation.occupancy)
        if values.shape != tile.known_mask.shape:
            raise ValueError("prediction shape must match model canvas")
        occupancy = values[y0:y1, x0:x1]
        if not np.isfinite(occupancy).all() or np.any((occupancy < 0) | (occupancy > 1)):
            raise ValueError("known occupancy must contain finite probabilities")
        extent = reference.screen_to_input(tile.input_to_screen(box))
        # Remove only floating arithmetic noise at integer raster edges.
        rounded = np.rint(extent)
        extent = np.where(np.abs(extent - rounded) <= 1e-9, rounded, extent)
        parts.append((extent, occupancy))
    if not parts:
        return None
    extents = np.array([extent for extent, _ in parts])
    left, top = np.floor(extents[:, :2].min(axis=0)).astype(int)
    right, bottom = np.ceil(extents[:, 2:].max(axis=0)).astype(int)
    shape = (bottom - top, right - left)
    total = np.zeros(shape, dtype=np.float64)
    weights = np.zeros(shape, dtype=np.float64)
    for (x0, y0, x1, y1), values in parts:
        # Half-open known bounds: include centers at the leading edge,
        # exclude centers at the trailing edge. Initial aligned tiles are
        # unchanged, including zero-overlap seams.
        first_x, first_y, last_x, last_y = np.ceil(
            np.array((x0, y0, x1, y1)) - 0.5 - 1e-9
        ).astype(int)
        if first_x >= last_x or first_y >= last_y:
            continue
        h, w = values.shape
        if (x0 == first_x and x1 == last_x and last_x - first_x == w
                and y0 == first_y and y1 == last_y and last_y - first_y == h):
            # Initial tiles share this raster; no resampling is necessary.
            samples = values
            wx, wy = _taper(np.arange(w), w), _taper(np.arange(h), h)
        else:
            xl, xu, xf, wx = _sample_axis(first_x, last_x, x0, x1, w)
            yl, yu, yf, wy = _sample_axis(first_y, last_y, y0, y1, h)
            upper = values[yl[:, None], xl] * (1 - xf) + values[yl[:, None], xu] * xf
            lower = values[yu[:, None], xl] * (1 - xf) + values[yu[:, None], xu] * xf
            samples = upper * (1 - yf[:, None]) + lower * yf[:, None]
        weight = wy[:, None] * wx
        region = np.s_[first_y - top:last_y - top, first_x - left:last_x - left]
        total[region] += samples * weight
        weights[region] += weight
    occupancy = np.full(shape, np.nan, dtype=np.float32)
    np.divide(total, weights, out=occupancy, where=weights > 0)
    source_box = tuple(float(v) for v in reference.input_to_screen((left, top, right, bottom)))
    return BoundaryOccupancyEvidence(occupancy, weights, source_box)
