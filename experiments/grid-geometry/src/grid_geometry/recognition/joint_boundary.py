"""Evidence for joint occupancy and directional-boundary reconstruction.

Coordinates use pixel boundaries; pixel centers are at half-integers. The
caller supplies already fused probabilities and a shared boolean coverage mask.
This module extracts evidence only: it selects no rectangle or physical side.
"""
from dataclasses import dataclass
import math

import numpy as np

from .global_geometry import BoundarySettings, RectangularSettings
from .rectangular_occupancy import _at, _prefix, integrate_cells


@dataclass(frozen=True)
class StripEvidence:
    """Matrices indexed by perpendicular line then tangential cell segment."""
    interior_mean: np.ndarray
    exterior_mean: np.ndarray
    interior_coverage: np.ndarray
    exterior_coverage: np.ndarray
    transition: np.ndarray


@dataclass(frozen=True)
class BoundaryInterval:
    """Evidence at each shared pixel-center position for one side interval."""
    lattice_index: int
    lattice_coordinate: float
    positions: np.ndarray
    residual_cells: np.ndarray
    observed: np.ndarray
    expected: int
    response: np.ndarray
    mean: np.ndarray


@dataclass(frozen=True)
class JointEvidence:
    cells: object
    occupancy_prefix: np.ndarray
    observed_prefix: np.ndarray
    signed_prefix: np.ndarray
    transitions: dict
    boundary_fields: np.ndarray
    known: np.ndarray
    domain: tuple
    max_residual_cells: float
    max_work: int

    def rectangle_totals(self, left, top, right, bottom):
        """Return occupied area, observed area and signed score for cell offsets."""
        rows, columns = self.cells.coverage.shape
        if not (0 <= left < right <= columns and 0 <= top < bottom <= rows):
            raise ValueError("rectangle must be a nonempty cell-offset interval")
        def total(prefix):
            return float(prefix[bottom, right] - prefix[top, right]
                         - prefix[bottom, left] + prefix[top, left])
        return (total(self.occupancy_prefix), total(self.observed_prefix), total(self.signed_prefix))

    def boundary_interval(self, side, lattice_index, first, last, *, physical_coordinate=None):
        """Measure every perpendicular pixel center over [first, last) lattice cells.

        Indices are relative to the supplied lattice origins, not array offsets.
        Positions are shared across the entire interval. An entirely unobserved
        position has a NaN mean and must not be interpreted as a physical side.
        A requested continuous coordinate is linearly sampled only where both
        neighboring pixel centers are known; selection and refinement belong
        to the caller.
        """
        if side not in ("left", "right", "top", "bottom"):
            raise ValueError("unknown side")
        vertical = side in ("left", "right")
        perpendicular = self.cells.x_edges if vertical else self.cells.y_edges
        tangential = self.cells.y_edges if vertical else self.cells.x_edges
        line_start = self.cells.x_start if vertical else self.cells.y_start
        segment_start = self.cells.y_start if vertical else self.cells.x_start
        if any(type(v) is not int for v in (lattice_index, first, last)):
            raise ValueError("indices must be integers")
        line_offset = lattice_index - line_start
        a, b = first - segment_start, last - segment_start
        if not (0 <= line_offset < len(perpendicular) and 0 <= a < b < len(tangential)):
            raise ValueError("line or interval is outside the lattice domain")
        line = float(perpendicular[line_offset])
        pitch = float(perpendicular[1] - perpendicular[0])
        height, width = self.known.shape
        across_size, along_size = (width, height) if vertical else (height, width)
        across_low, along_low, across_high, along_high = (
            self.domain if vertical else
            (self.domain[1], self.domain[0], self.domain[3], self.domain[2])
        )
        low = max(0, math.ceil(across_low - .5), math.ceil(line - self.max_residual_cells * pitch - .5))
        high = min(across_size, math.ceil(across_high - .5), math.floor(line + self.max_residual_cells * pitch - .5) + 1)
        positions = np.arange(low, max(low, high), dtype=int)
        if physical_coordinate is not None:
            coordinate = float(physical_coordinate)
            if (not math.isfinite(coordinate) or not across_low <= coordinate < across_high
                    or abs(coordinate - line) > self.max_residual_cells * pitch):
                raise ValueError("physical coordinate is outside the search band or domain")
            position = math.floor(coordinate - .5)
            fraction = coordinate - (position + .5)
            if position < 0 or position >= across_size or (fraction and position + 1 >= across_size):
                raise ValueError("physical coordinate cannot be sampled")
            if fraction and not across_low <= position + 1.5 < across_high:
                raise ValueError("interpolation neighbor is outside the domain")
            if not across_low <= position + .5 < across_high:
                raise ValueError("interpolation neighbor is outside the domain")
            positions = np.array([position], dtype=int)
        else:
            fraction = 0.0
        edges = tangential[a:b + 1]
        starts = np.ceil(edges[:-1] + .2 * np.diff(edges) - .5).astype(int)
        ends = np.ceil(edges[1:] - .2 * np.diff(edges) - .5).astype(int)
        expected = int(np.maximum(ends - starts, 0).sum())
        starts = np.clip(starts, max(0, math.ceil(along_low - .5)), min(along_size, math.ceil(along_high - .5)))
        ends = np.clip(ends, max(0, math.ceil(along_low - .5)), min(along_size, math.ceil(along_high - .5)))
        work = len(positions) * int(np.maximum(ends - starts, 0).sum())
        if work > self.max_work:
            raise ValueError("boundary interval exceeds work limit")
        counts = np.zeros(len(positions), dtype=np.int64)
        response = np.zeros(len(positions), dtype=float)
        values = self.boundary_fields[("left", "right", "top", "bottom").index(side)]
        for start, end in zip(starts, ends):
            for index, position in enumerate(positions):
                mask = self.known[start:end, position] if vertical else self.known[position, start:end]
                samples = values[start:end, position] if vertical else values[position, start:end]
                if fraction:
                    neighbor_mask = self.known[start:end, position + 1] if vertical else self.known[position + 1, start:end]
                    neighbor = values[start:end, position + 1] if vertical else values[position + 1, start:end]
                    mask = mask & neighbor_mask
                    samples = (1 - fraction) * samples[mask] + fraction * neighbor[mask]
                    response[index] += float(samples.sum())
                else:
                    response[index] += float(samples[mask].sum())
                counts[index] += int(mask.sum())
        means = np.full(len(positions), np.nan)
        np.divide(response, counts, out=means, where=counts > 0)
        coordinates = positions.astype(float) + .5 + fraction
        return BoundaryInterval(lattice_index, line, coordinates, (coordinates - line) / pitch,
                                counts, expected, response, means)


def _strip_arrays(integrals, lines, segments, pitch, domain, vertical, leading):
    """Fractionally integrate central strips; missing area remains unknown."""
    shape = (len(lines), len(segments) - 1)
    interior = np.full(shape, np.nan)
    exterior = np.full(shape, np.nan)
    inside_coverage = np.zeros(shape)
    outside_coverage = np.zeros(shape)
    left, top, right, bottom = domain
    full_area = .3 * pitch * .6 * np.diff(segments)
    for i, line in enumerate(lines):
        sign = 1 if leading else -1
        for j, (start, end) in enumerate(zip(segments[:-1], segments[1:])):
            along0 = start + .2 * (end - start)
            along1 = end - .2 * (end - start)
            for side, mean, coverage in ((1, interior, inside_coverage), (-1, exterior, outside_coverage)):
                across0, across1 = sorted((line + sign * side * .15 * pitch, line + sign * side * .45 * pitch))
                x0, y0, x1, y1 = ((across0, along0, across1, along1) if vertical
                                  else (along0, across0, along1, across1))
                x0, x1 = max(left, x0), min(right, x1)
                y0, y1 = max(top, y0), min(bottom, y1)
                if x0 >= x1 or y0 >= y1:
                    continue
                def area(prefix):
                    values = _at(prefix, np.array([x0, x1]), np.array([y0, y1]))
                    return float(values[1, 1] - values[0, 1] - values[1, 0] + values[0, 0])
                observed = max(0., area(integrals[1]))
                if observed > 0:
                    mean[i, j] = np.clip(area(integrals[0]) / observed, 0., 1.)
                    coverage[i, j] = np.clip(observed / full_area[j], 0., 1.)
    return StripEvidence(interior, exterior, inside_coverage, outside_coverage, interior - exterior)


def extract_evidence(occupancy, boundaries, known, *, pitch_x, pitch_y, origin_x, origin_y,
                     domain, boundary_settings=None, rectangular_settings=None):
    """Extract bounded cell and strip evidence without fitting or selecting geometry."""
    boundary_settings = BoundarySettings() if boundary_settings is None else boundary_settings
    rectangular_settings = RectangularSettings() if rectangular_settings is None else rectangular_settings
    values = np.asarray(occupancy, dtype=float)
    coverage = np.asarray(known)
    maps = np.asarray(boundaries, dtype=float)
    if values.ndim != 2 or not values.size or coverage.shape != values.shape or coverage.dtype != np.bool_:
        raise ValueError("occupancy and boolean coverage must be matching nonempty arrays")
    if maps.shape != (4, *values.shape):
        raise ValueError("boundary probabilities must have shape (4, height, width)")
    if not np.isfinite(maps[:, coverage]).all() or np.any((maps[:, coverage] < 0) | (maps[:, coverage] > 1)):
        raise ValueError("observed boundaries must contain finite probabilities")
    if (not all(math.isfinite(v) for v in (pitch_x, pitch_y, origin_x, origin_y))
            or min(pitch_x, pitch_y) <= 0 or len(domain) != 4
            or not all(math.isfinite(v) for v in domain)):
        raise ValueError("invalid lattice or domain")
    left, top, right, bottom = domain
    height, width = values.shape
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError("domain must be nonempty and inside the array")
    nx = math.ceil((right - origin_x) / pitch_x) - math.floor((left - origin_x) / pitch_x)
    ny = math.ceil((bottom - origin_y) / pitch_y) - math.floor((top - origin_y) / pitch_y)
    work = 2 * ((nx + 1) * ny + (ny + 1) * nx)
    if nx * ny > rectangular_settings.max_cells or work > rectangular_settings.max_search_work:
        raise ValueError("evidence extraction exceeds work limit")
    cells = integrate_cells(values, coverage, pitch_x=pitch_x, pitch_y=pitch_y,
                            origin_x=origin_x, origin_y=origin_y, domain=domain)
    integral = (_prefix(np.where(coverage, values, 0.)), _prefix(coverage.astype(float)))
    transitions = {}
    for side, vertical, leading in (("left", True, True), ("right", True, False),
                                    ("top", False, True), ("bottom", False, False)):
        transitions[side] = _strip_arrays(
            integral,
            cells.x_edges if vertical else cells.y_edges,
            cells.y_edges if vertical else cells.x_edges,
            pitch_x if vertical else pitch_y,
            domain,
            vertical,
            leading,
        )
    return JointEvidence(
        cells,
        _prefix(cells.integrated_occupancy),
        _prefix(cells.observed_area),
        _prefix(cells.signed_evidence),
        transitions,
        maps.copy(),
        coverage.copy(),
        tuple(domain),
        boundary_settings.max_residual_cells,
        rectangular_settings.max_search_work,
    )


@dataclass(frozen=True)
class ReconstructionSettings:
    """Provisional per-source proposal budget; no acceptance thresholds."""
    candidates_per_source: int = 4

    def __post_init__(self):
        if type(self.candidates_per_source) is not int or self.candidates_per_source < 1:
            raise ValueError("candidates_per_source must be a positive integer")


@dataclass(frozen=True)
class SideCandidate:
    index: int
    sources: tuple
    occupancy_support: float
    boundary_support: float


@dataclass(frozen=True)
class SideMeasurement:
    lattice_index: int
    lattice_coordinate: float
    physical_position: float | None
    residual_cells: float | None
    probability: float | None
    coverage: float
    observed: int
    expected: int
    signed_evidence: float
    score: float
    transition: float | None
    transition_coverage: float


@dataclass(frozen=True)
class GeometryHypothesis:
    indices: tuple
    edges: tuple
    rows: int
    columns: int
    occupancy_score: float
    boundary_score: float
    score: float
    interior_observed_area: float
    interior_coverage: float
    mean_interior_occupancy: float | None
    explained_occupancy_fraction: float | None
    unexplained_exterior_occupancy: float
    signed_occupancy: float
    sides: dict
    candidate_sources: dict


@dataclass(frozen=True)
class ReconstructionResult:
    hypothesis: GeometryHypothesis | None
    alternative: GeometryHypothesis | None
    side_alternatives: dict
    score_margin: float | None
    side_margins: dict
    changed_indices: tuple
    tie_count: int
    candidates: dict
    status: str
    reason: str | None
    diagnostics: dict


class _WorkLimit(Exception):
    pass


def reconstruct(evidence, *, settings=None, boundary_settings=None, rectangular_settings=None, cache=True):
    """Rank a bounded set of rectangles without deciding board acceptance.

    Results are complete only when every combination of retained candidates was
    evaluated. Candidate proposals are bounded and are not an exhaustive search
    of all lattice rectangles. Indices always refer to the original lattice.
    """
    from itertools import product

    settings = ReconstructionSettings() if settings is None else settings
    boundary_settings = BoundarySettings() if boundary_settings is None else boundary_settings
    rectangular_settings = RectangularSettings() if rectangular_settings is None else rectangular_settings
    if boundary_settings.max_residual_cells != evidence.max_residual_cells:
        raise ValueError("boundary search tolerance differs from extracted evidence")
    if type(cache) is not bool:
        raise ValueError("cache must be boolean")
    budget = min(evidence.max_work, rectangular_settings.max_search_work)
    stats = {
        "work": 0,
        "work_limit": budget,
        "candidate_counts": {},
        "evaluated_combinations": 0,
        "boundary_queries": 0,
        "cache_hits": 0,
    }
    candidates = {}
    memo = {}
    sides = ("left", "right", "top", "bottom")
    cells = evidence.cells
    rows, columns = cells.coverage.shape
    total_mass = float(cells.integrated_occupancy.sum())

    def charge(amount):
        if stats["work"] + amount > budget:
            raise _WorkLimit
        stats["work"] += amount

    def query(side, index, first, last, coordinate=None):
        key = (side, index, first, last, coordinate)
        if cache and key in memo:
            charge(1)
            stats["cache_hits"] += 1
            return memo[key]
        vertical = side in ("left", "right")
        edges = cells.y_edges if vertical else cells.x_edges
        offset = cells.y_start if vertical else cells.x_start
        lo, hi = first - offset, last - offset
        lengths = np.diff(edges[lo:hi + 1])
        # Upper-bound the pixel samples visited by boundary_interval, including
        # interpolation's two input pixels and small fractional segment edges.
        count = int(np.ceil(.6 * lengths + 2).sum())
        pitch_edges = cells.x_edges if vertical else cells.y_edges
        band = 1 if coordinate is not None else math.ceil(2 * evidence.max_residual_cells * (pitch_edges[1] - pitch_edges[0])) + 2
        charge(max(1, count * band * (2 if coordinate is not None else 1)))
        stats["boundary_queries"] += 1
        result = evidence.boundary_interval(side, index, first, last, physical_coordinate=coordinate)
        if cache:
            memo[key] = result
        return result

    def positive_scores(result):
        if not result.expected:
            return np.zeros(len(result.positions))
        return np.maximum(0., np.where(result.observed > 0,
                                      (2 * result.response - result.observed) / result.expected, 0.))

    def proposal_candidates(side):
        vertical = side in ("left", "right")
        strip = evidence.transitions[side]
        line_start = cells.x_start if vertical else cells.y_start
        segment_start = cells.y_start if vertical else cells.x_start
        nlines, nsegments = strip.transition.shape
        occupancy_scores = []
        boundary_scores = []
        for line in range(nlines):
            charge(nsegments + 1)
            valid = np.isfinite(strip.transition[line])
            support = np.minimum(strip.interior_coverage[line], strip.exterior_coverage[line])
            values = np.where(valid, np.maximum(strip.transition[line], 0.) * support, 0.)
            # Sum supported positive transitions without requiring the whole
            # observation to contain a board side.
            occupancy_score = float(values.sum())
            boundary_score = 0.
            for segment in range(nsegments):
                measured = query(side, line_start + line, segment_start + segment, segment_start + segment + 1)
                scores = positive_scores(measured)
                if len(scores):
                    boundary_score = max(boundary_score, float(scores.max()))
            occupancy_scores.append(occupancy_score)
            boundary_scores.append(boundary_score)
        selected = {}
        for source, scores in (("occupancy", occupancy_scores), ("boundary", boundary_scores)):
            ranked = sorted(range(nlines), key=lambda i: (-scores[i], i))
            for i in [i for i in ranked if scores[i] > 0][:settings.candidates_per_source]:
                selected.setdefault(i, set()).add(source)
        # Edges of actually observed cells are visible extent proposals, never
        # assertions that a physical boundary exists at those coordinates.
        observed = cells.observed_area > 0
        axis = np.any(observed, axis=0 if vertical else 1)
        indices = np.flatnonzero(axis)
        if len(indices):
            extent = int(indices[0]) if side in ("left", "top") else int(indices[-1]) + 1
            selected.setdefault(extent, set()).add("visible_extent")
        return tuple(SideCandidate(line_start + i, tuple(sorted(sources)), occupancy_scores[i], boundary_scores[i])
                     for i, sources in sorted(selected.items()))

    def side_measurement(side, index, first, last):
        result = query(side, index, first, last)
        scores = positive_scores(result)
        available = np.flatnonzero(result.observed > 0)
        chosen = None
        if len(available):
            chosen = min(available, key=lambda i: (-scores[i], -result.observed[i],
                                                   abs(result.residual_cells[i]), result.positions[i]))
        line = result.lattice_coordinate
        if chosen is None:
            position, probability, observed, score = None, None, 0, 0.
        else:
            observed = int(result.observed[chosen])
            probability = float(result.mean[chosen])
            score = float(scores[chosen])
            position = float(result.positions[chosen])
            # Parabolic refinement uses the same coverage-weighted evidence;
            # accept only when it retains support and does not worsen the score.
            if (0 < chosen < len(scores) - 1 and result.observed[chosen - 1] > 0
                    and result.observed[chosen + 1] > 0):
                a, b, c = (float(v) for v in scores[chosen - 1:chosen + 2])
                curvature = a - 2 * b + c
                if curvature < -1e-12 and b > a and b > c:
                    proposed = position + float(np.clip(.5 * (a - c) / curvature, -.5, .5))
                    try:
                        refined = query(side, index, first, last, proposed)
                    except ValueError:
                        refined = None
                    if refined is not None and refined.observed[0] >= observed:
                        refined_score = float(positive_scores(refined)[0])
                        if refined_score >= score:
                            position = float(refined.positions[0])
                            probability = float(refined.mean[0])
                            observed = int(refined.observed[0])
                            score = refined_score
        coverage = observed / result.expected if result.expected else 0.
        signed = coverage * (2 * probability - 1) if probability is not None else 0.
        # Weak or absent responses are retained diagnostically, but they do not
        # claim a physical termination.
        physical = position if score > 0 else None
        strip = evidence.transitions[side]
        vertical = side in ("left", "right")
        line_offset = index - (cells.x_start if vertical else cells.y_start)
        segment_offset = cells.y_start if vertical else cells.x_start
        a, b = first - segment_offset, last - segment_offset
        charge(b - a)
        values = strip.transition[line_offset, a:b]
        weights = np.minimum(strip.interior_coverage[line_offset, a:b], strip.exterior_coverage[line_offset, a:b])
        mask = np.isfinite(values) & (weights > 0)
        transition = float(np.average(values[mask], weights=weights[mask])) if mask.any() else None
        transition_coverage = float(weights[mask].sum() / (b - a))
        pitch = (cells.x_edges[1] - cells.x_edges[0]) if vertical else (cells.y_edges[1] - cells.y_edges[0])
        return SideMeasurement(index, line, physical, (physical - line) / pitch if physical is not None else None,
                               probability, coverage, observed, result.expected, signed, score,
                               transition, transition_coverage)

    try:
        for side in sides:
            candidates[side] = proposal_candidates(side)
            stats["candidate_counts"][side] = len(candidates[side])
        if total_mass <= 0 or not all(candidates.values()):
            return ReconstructionResult(None, None, {}, None, {}, (), 0, candidates, "no_evidence",
                                        "no occupied mass or viable side candidates", stats)
        best = None
        alternative = None
        tie_count = 0
        side_alternatives = {side: None for side in sides}
        # Retaining only ranked alternatives bounds memory; candidates are unique
        # by lattice index, so no rectangle can be enumerated twice.
        def rank(hypothesis):
            return (-hypothesis.score, hypothesis.indices)
        for left, right, top, bottom in product(*(candidates[s] for s in sides)):
            charge(1)
            if left.index >= right.index or top.index >= bottom.index:
                continue
            l, r = left.index - cells.x_start, right.index - cells.x_start
            t, b = top.index - cells.y_start, bottom.index - cells.y_start
            mass, area, signed = evidence.rectangle_totals(l, t, r, b)
            denominator = area + total_mass - mass
            if area <= 0 or denominator <= 0:
                continue
            occupancy_score = mass / denominator
            measurements = {
                "left": side_measurement("left", left.index, top.index, bottom.index),
                "right": side_measurement("right", right.index, top.index, bottom.index),
                "top": side_measurement("top", top.index, left.index, right.index),
                "bottom": side_measurement("bottom", bottom.index, left.index, right.index),
            }
            boundary_score = sum(m.score for m in measurements.values()) / 4
            h = GeometryHypothesis(
                (left.index, top.index, right.index, bottom.index),
                (float(cells.x_edges[l]), float(cells.y_edges[t]), float(cells.x_edges[r]), float(cells.y_edges[b])),
                b - t,
                r - l,
                occupancy_score,
                boundary_score,
                occupancy_score + boundary_settings.boundary_weight * boundary_score,
                area,
                area / ((r - l) * (b - t) * cells.full_area),
                mass / area,
                mass / total_mass,
                max(0., total_mass - mass),
                signed,
                measurements,
                {side: candidate.sources for side, candidate in zip(sides, (left, right, top, bottom))},
            )
            stats["evaluated_combinations"] += 1
            if best is None or h.score > best.score:
                best, alternative = h, best
                tie_count = 1
            elif rank(h) < rank(best):
                best, alternative = h, best
                tie_count += 1
            else:
                if h.score == best.score:
                    tie_count += 1
                if alternative is None or rank(h) < rank(alternative):
                    alternative = h
            # Per-side alternatives depend on the final winner, so compute them
            # in a second pass below without retaining every hypothesis.
        if best is None:
            return ReconstructionResult(None, None, {}, None, {}, (), 0, candidates, "no_evidence",
                                        "no supported valid rectangle", stats)
        # A second bounded pass reuses cached measurements and keeps only the
        # strongest rectangle changing each side of the final winner.
        for left, right, top, bottom in product(*(candidates[s] for s in sides)):
            charge(1)
            indices = (left.index, top.index, right.index, bottom.index)
            if left.index >= right.index or top.index >= bottom.index or indices == best.indices:
                continue
            l, r = left.index - cells.x_start, right.index - cells.x_start
            t, b = top.index - cells.y_start, bottom.index - cells.y_start
            mass, area, signed = evidence.rectangle_totals(l, t, r, b)
            denominator = area + total_mass - mass
            if area <= 0 or denominator <= 0:
                continue
            measurements = {
                "left": side_measurement("left", left.index, top.index, bottom.index),
                "right": side_measurement("right", right.index, top.index, bottom.index),
                "top": side_measurement("top", top.index, left.index, right.index),
                "bottom": side_measurement("bottom", bottom.index, left.index, right.index),
            }
            boundary_score = sum(m.score for m in measurements.values()) / 4
            h = GeometryHypothesis(indices, (float(cells.x_edges[l]), float(cells.y_edges[t]), float(cells.x_edges[r]), float(cells.y_edges[b])),
                                   b - t, r - l, mass / denominator, boundary_score,
                                   mass / denominator + boundary_settings.boundary_weight * boundary_score,
                                   area, area / ((r-l)*(b-t)*cells.full_area), mass / area, mass / total_mass,
                                   max(0., total_mass-mass), signed, measurements,
                                   {side: candidate.sources for side, candidate in zip(sides, (left, right, top, bottom))})
            for side, position in (("left", 0), ("top", 1), ("right", 2), ("bottom", 3)):
                if indices[position] != best.indices[position]:
                    previous = side_alternatives[side]
                    if previous is None or rank(h) < rank(previous):
                        side_alternatives[side] = h
        margin = best.score - alternative.score if alternative is not None else None
        side_margins = {side: best.score - h.score if h is not None else None for side, h in side_alternatives.items()}
        changed = tuple(side for side, i in (("left", 0), ("top", 1), ("right", 2), ("bottom", 3))
                        if alternative is not None and alternative.indices[i] != best.indices[i])
        return ReconstructionResult(best, alternative, side_alternatives, margin, side_margins, changed,
                                    tie_count, candidates, "complete", None, stats)
    except _WorkLimit:
        return ReconstructionResult(None, None, {}, None, {}, (), 0, candidates, "incomplete",
                                    "aggregate reconstruction work limit exceeded", stats)
