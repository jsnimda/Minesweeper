"""Numeric lattice agreement in continuous source coordinates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LatticeConsensus:
    pitch_x: float
    pitch_y: float
    origin_x: float
    origin_y: float
    inliers: tuple[int, ...]
    rejected: tuple[int, ...]
    ambiguous: bool
    residual_x: float = 0.
    residual_y: float = 0.


def periodic_distance(a, b, pitch):
    return abs((a - b + pitch / 2) % pitch - pitch / 2)


def _consensus_coordinates(coordinates, confidence, count, *, pitch_tolerance=.05, phase_tolerance=.20):
    """Shared numeric consensus of source (pitch, nearby edge anchor) pairs.

    Keys are original observation indices. Confidence is evaluated lazily for
    the weighted long-baseline fit. No local rectangle is required here.
    """
    if not coordinates:
        return None

    def compatible(i, j):
        for (p, x), (q, y) in zip(coordinates[i], coordinates[j]):
            # Compare phases at the midpoint; extrapolating each fitted origin
            # from its own tile to coordinate zero amplifies pitch error.
            middle = (x + y) / 2
            xa = x + round((middle-x)/p)*p
            yb = y + round((middle-y)/q)*q
            if abs(p - q) / min(p, q) > pitch_tolerance or periodic_distance(xa, yb, (p + q) / 2) > phase_tolerance * min(p, q):
                return False
        return True
    clusters = [[j for j in coordinates if compatible(i, j)] for i in coordinates]
    clusters.sort(key=len, reverse=True)
    chosen = clusters[0]
    # A conflicting cluster with the same support is not a unique solution.
    chosen_ids = set(chosen)
    ambiguous = any(len(c) == len(chosen) and set(c) != chosen_ids for c in clusters[1:])
    result, residuals = [], []
    for axis in range(2):
        pairs = [coordinates[i][axis] for i in chosen]
        pitch = float(np.median([p for p, _ in pairs]))
        reference = pairs[0][1]
        positions = np.array([x for _, x in pairs])
        indices = np.rint((positions-reference)/pitch)
        # Long-baseline fit is useful only when the span constrains pitch;
        # local phase observations alone cannot resolve an integer alias.
        if len(pairs) >= 3 and np.ptp(indices) >= 4:
            weights = [confidence(i, axis) for i in chosen]
            fitted_pitch, fitted_origin = np.polyfit(indices, positions, 1, w=np.sqrt(weights))
            if abs(fitted_pitch-pitch) <= pitch_tolerance*pitch:
                pitch = float(fitted_pitch)
                reference = float(fitted_origin)
        aligned = positions - np.rint((positions-reference)/pitch)*pitch
        origin = float(np.median(aligned))
        residuals.append(float(np.max(np.abs(aligned-origin))))
        result.extend((pitch, origin % pitch))
    indices = tuple(chosen)
    return LatticeConsensus(result[0], result[2], result[1], result[3], indices,
                            tuple(i for i in range(count) if i not in indices), ambiguous,
                            residuals[0], residuals[1])
