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
