"""Fit one source-coordinate lattice from compact, spatially aligned phase.

No dense phase raster, local board extent or physical boundaries are needed.
The reference sampling raster is the first observation's input coordinate
system. All reported lattice coordinates are in original screenshot units.
"""
from dataclasses import dataclass
import math
from time import perf_counter

import numpy as np

from .frequency import LatticeSettings, frequency_candidates
from .phase_evidence import PhaseProjection
from .lattice_consensus import LatticeConsensus, _consensus_coordinates


@dataclass(frozen=True)
class PhaseObservation:
    projection: PhaseProjection
    source_offset: tuple[float, float]  # Source position of canvas edge (0, 0).
    scale: tuple[float, float]  # Input pixels per source pixel.

    @classmethod
    def from_prepared(cls, projection, tile):
        return cls(
            projection=projection,
            source_offset=tuple(map(float, tile.input_to_screen((0, 0)))),
            scale=(tile.crop_transform.scale_x, tile.crop_transform.scale_y),
        )


@dataclass(frozen=True)
class CombinedPhaseSignal:
    signal: np.ndarray
    support: np.ndarray
    start: int  # Leading edge in the reference input raster.


@dataclass(frozen=True)
class PhaseAxisCheck:
    magnitude: float
    coherence: float
    residual: float  # Absolute phase offset in source pixels.
    agrees: bool


@dataclass(frozen=True)
class GlobalPhaseResult:
    lattice: LatticeConsensus | None
    method: str
    signals: tuple[CombinedPhaseSignal, CombinedPhaseSignal] | None
    checks: tuple[tuple[PhaseAxisCheck | None, PhaseAxisCheck | None], ...]
    reasons: tuple[str, ...]
    timings_ms: dict[str, float]


def _validated(observations):
    observations = tuple(observations)
    for observation in observations:
        if not isinstance(observation, PhaseObservation):
            raise ValueError("expected PhaseObservation")
        offset = np.asarray(observation.source_offset, dtype=float)
        scale = np.asarray(observation.scale, dtype=float)
        if (offset.shape != (2,) or scale.shape != (2,) or not np.isfinite(offset).all()
                or not np.isfinite(scale).all() or np.any(scale <= 0)):
            raise ValueError("invalid phase observation transform")
        for signal, support in _axes(observation):
            if (signal.ndim != 1 or not signal.size or support.shape != signal.shape
                    or not np.isfinite(signal).all() or not np.isfinite(support).all()
                    or np.any(support < 0)):
                raise ValueError("expected finite phase vectors and nonnegative matching support")
    return observations


def _axes(observation):
    p = observation.projection
    return ((np.asarray(p.x), np.asarray(p.x_support)), (np.asarray(p.y), np.asarray(p.y_support)))


def _align_axis(observations, axis):
    reference = observations[0]
    parts = []
    for observation in observations:
        signal, support = _axes(observation)[axis]
        indices = np.flatnonzero(support > 0)
        if not indices.size:
            continue
        # Input edge coordinates in the reference raster. Trim unsupported
        # exterior samples; preserve interior gaps and half-integer centers.
        ratio = reference.scale[axis] / observation.scale[axis]
        offset = (observation.source_offset[axis] - reference.source_offset[axis]) * reference.scale[axis]
        first, last = int(indices[0]), int(indices[-1]) + 1
        start = offset + first * ratio
        end = offset + last * ratio
        # Support is an orthogonal sum; express it in reference pixel units.
        weights = support[first:last].astype(np.float64) * (reference.scale[1-axis] / observation.scale[1-axis])
        parts.append((start, end, ratio, signal[first:last] * weights, weights))
    if not parts:
        return CombinedPhaseSignal(np.empty(0, dtype=np.complex128), np.empty(0), 0)
    # Snap numerical noise only; actual fractional offsets must be retained.
    def first_center(edge):
        return math.ceil(edge - .5 - 1e-9)

    start = min(first_center(part[0]) for part in parts)
    end = max(first_center(part[1]) for part in parts)
    numerator = np.zeros(end-start, dtype=np.complex128)
    weights = np.zeros(end-start, dtype=np.float64)
    for left, right, ratio, values, support in parts:
        lo, hi = first_center(left), first_center(right)
        if hi <= lo:
            continue
        target = slice(lo-start, hi-start)
        if abs(ratio-1) <= 1e-12 and abs(left-round(left)) <= 1e-9:
            numerator[target] += values
            weights[target] += support
            continue
        # Resample weighted complex numerators and support, never angles.
        # A target center falling in an unsupported input pixel stays unknown.
        positions = (np.arange(lo, hi, dtype=float) + .5 - left) / ratio - .5
        nearest = np.clip(np.floor(positions + .5).astype(int), 0, len(support)-1)
        valid = support[nearest] > 0
        positions = np.clip(positions, 0, len(support)-1)
        indices = np.arange(len(support))
        numerator[target] += np.where(valid, np.interp(positions, indices, values), 0)
        weights[target] += np.where(valid, np.interp(positions, indices, support), 0)
    signal = np.divide(numerator, weights, out=np.zeros_like(numerator), where=weights > 0)
    return CombinedPhaseSignal(signal, weights, start)


def combine_phase_signals(observations):
    """Return X/Y weighted complex signals, with gaps remaining zero support."""
    observations = _validated(observations)
    if not observations:
        raise ValueError("phase combination needs a reference observation")
    return tuple(_align_axis(observations, axis) for axis in range(2))


def _candidates(signal, support, settings, ratio=1.0):
    if not np.any(support > 0):
        return []
    indices = np.flatnonzero(support > 0)
    # Two observed periods are required for a frequency estimate. Gaps do
    # not count as samples, even if the enclosing span is long.
    lower = max(2.0, settings.min_pitch * ratio)
    upper = settings.max_pitch * ratio
    if upper <= lower or len(indices) < 2 * lower:
        return []
    return [c for c in frequency_candidates(
        signal, support, min_pitch=lower, max_pitch=upper,
        limit=settings.frequency_limit, refinement="interpolated",
    ) if (c.magnitude >= settings.min_magnitude and c.coherence >= settings.min_coherence
          and len(indices) >= 2 * c.pitch)]


def _select_pair(candidates, scale, settings):
    joint = []
    for x in candidates[0]:
        for y in candidates[1]:
            ratio = math.log((x.pitch / scale[0]) / (y.pitch / scale[1]))
            prior = settings.square_weight * math.exp(-ratio**2 / (2 * settings.square_tau**2))
            joint.append(((x.coherence+y.coherence)/2 + prior, x, y))
    joint.sort(key=lambda item: item[0], reverse=True)
    if not joint:
        return None, "insufficient_phase_evidence"
    if len(joint) > 1 and joint[0][0] - joint[1][0] < settings.ambiguity_margin:
        return None, "competing_frequency_hypotheses"
    return joint[0][1:], None


def _local_fit(observation, reference_scale, settings):
    candidates = [
        _candidates(signal, support, settings, observation.scale[axis] / reference_scale[axis])
        for axis, (signal, support) in enumerate(_axes(observation))
    ]
    return _select_pair(candidates, observation.scale, settings)


def estimate_local_phase_lattice(observation, *, settings=LatticeSettings()):
    """Estimate pitch/origin from one compact observation, without a rectangle.

    Settings' pitch limits are in this observation's input pixels. This is
    also usable for preliminary scale selection in a later integration step.
    """
    (observation,) = _validated((observation,))
    pair, _ = _local_fit(observation, observation.scale, settings)
    if pair is None:
        return None
    pitches = tuple(c.pitch / s for c, s in zip(pair, observation.scale))
    origins = tuple((o+c.origin_mod_pitch/s) % p for o, c, s, p in zip(
        observation.source_offset, pair, observation.scale, pitches,
    ))
    return LatticeConsensus(*pitches, *origins, (0,), (), False)


def _local_consensus(observations, settings, phase_tolerance):
    coordinates, qualities = {}, {}
    for index, observation in enumerate(observations):
        pair, _ = _local_fit(observation, observations[0].scale, settings)
        if pair is None:
            continue
        axes, confidence = [], []
        for axis, (candidate, (_, support)) in enumerate(zip(pair, _axes(observation))):
            supported = np.flatnonzero(support > 0)
            middle = (supported[0]+supported[-1]+1)/2
            anchor = candidate.origin_mod_pitch + round((middle-candidate.origin_mod_pitch)/candidate.pitch)*candidate.pitch
            scale = observation.scale[axis]
            axes.append((candidate.pitch/scale, observation.source_offset[axis]+anchor/scale))
            confidence.append(max(.01, candidate.coherence*candidate.magnitude))
        coordinates[index] = axes
        qualities[index] = confidence
    return _consensus_coordinates(
        coordinates, lambda i, axis: qualities[i][axis], len(observations),
        phase_tolerance=phase_tolerance,
    )


def _check_lattice(observations, lattice, settings, phase_tolerance, min_inlier_fraction):
    checks, inliers, informative = [], [], []
    residuals = [[], []]
    covered_axes = set()
    for index, observation in enumerate(observations):
        pair = []
        for axis, (signal, support) in enumerate(_axes(observation)):
            total = float(support.sum(dtype=np.float64))
            mass = float(np.sum(np.abs(signal)*support, dtype=np.float64))
            if total <= 0 or mass <= 0 or np.count_nonzero(support) < 3 or mass / total < settings.min_magnitude:
                pair.append(None)
                continue
            pitch = (lattice.pitch_x, lattice.pitch_y)[axis]
            origin = (lattice.origin_x, lattice.origin_y)[axis]
            positions = observation.source_offset[axis] - origin + (np.arange(len(signal))+.5)/observation.scale[axis]
            correlation = np.sum(signal*support*np.exp(-2j*np.pi*positions/pitch))
            coherence = float(abs(correlation)/max(mass, 1e-12))
            residual = float(abs(np.angle(correlation))*pitch/(2*np.pi))
            pair.append(PhaseAxisCheck(mass/total, coherence, residual, coherence >= settings.min_coherence and residual <= phase_tolerance*pitch))
        checks.append(tuple(pair))
        available = [(axis, check) for axis, check in enumerate(pair) if check is not None]
        if available:
            informative.append(index)
            if all(check.agrees for _, check in available):
                inliers.append(index)
                for axis, check in available:
                    covered_axes.add(axis)
                    residuals[axis].append(check.residual)
    valid = bool(informative and covered_axes == {0, 1} and len(inliers) >= min_inlier_fraction*len(informative))
    if not valid:
        return None, tuple(checks)
    return LatticeConsensus(
        lattice.pitch_x, lattice.pitch_y, lattice.origin_x, lattice.origin_y,
        tuple(inliers), tuple(i for i in range(len(observations)) if i not in inliers),
        False, max(residuals[0]), max(residuals[1]),
    ), tuple(checks)


def estimate_global_phase_lattice(
    observations, *, settings=LatticeSettings(), phase_tolerance=.20,
    min_inlier_fraction=.75, fallback=True,
):
    """Fit two global FFTs, validate original signals, optionally fall back.

    Pitch limits are in the first observation's working raster. The normal
    path has no local FFTs or pairwise consensus. At least 75% of informative
    observations must agree by default; weak/empty signals do not vote.
    Fallback independently estimates compact local lattices, reuses the
    existing numerical consensus, and applies the same coherence check.
    Thresholds are provisional; this does not establish board acceptance.
    """
    if not (0 <= phase_tolerance < .5 and .5 < min_inlier_fraction <= 1):
        raise ValueError("invalid phase agreement settings")
    observations = _validated(observations)
    timings = {}
    if not observations:
        return GlobalPhaseResult(None, "unresolved", None, (), ("no_observations",), timings)
    started = perf_counter()
    combined = tuple(_align_axis(observations, axis) for axis in range(2))
    now = perf_counter()
    timings["signal_alignment"] = (now-started)*1000
    reference = observations[0]
    pair, reason = _select_pair(
        [_candidates(axis.signal, axis.support, settings) for axis in combined],
        reference.scale, settings,
    )
    next_time = perf_counter()
    timings["global_fft"] = (next_time-now)*1000
    checks = ()
    if pair is not None:
        pitches = tuple(c.pitch/s for c, s in zip(pair, reference.scale))
        origins = tuple((o+(a.start+c.origin_mod_pitch)/s) % p for o, a, c, s, p in zip(
            reference.source_offset, combined, pair, reference.scale, pitches,
        ))
        candidate = LatticeConsensus(*pitches, *origins, (), (), False)
        lattice, checks = _check_lattice(observations, candidate, settings, phase_tolerance, min_inlier_fraction)
        timings["global_coherence"] = (perf_counter()-next_time)*1000
        if lattice is not None:
            return GlobalPhaseResult(lattice, "global", combined, checks, (), timings)
        reason = "conflicting_phase_evidence"
    reasons = [reason]
    if fallback:
        now = perf_counter()
        candidate = _local_consensus(observations, settings, phase_tolerance)
        if candidate is None or candidate.ambiguous:
            reasons.append("missing_or_ambiguous_local_consensus")
        else:
            lattice, checks = _check_lattice(observations, candidate, settings, phase_tolerance, min_inlier_fraction)
            if lattice is not None:
                timings["local_fallback"] = (perf_counter()-now)*1000
                return GlobalPhaseResult(lattice, "local_fallback", combined, checks, tuple(reasons), timings)
            reasons.append("conflicting_local_consensus")
        timings["local_fallback"] = (perf_counter()-now)*1000
    return GlobalPhaseResult(None, "unresolved", combined, checks, tuple(reasons), timings)
