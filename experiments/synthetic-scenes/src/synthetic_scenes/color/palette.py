"""Seeded, bounded constraint search over quantized sRGB color candidates.

Import the public objects from this module. RGB values are integer triples; hue
is measured in degrees and lightness/chroma are in OKLCH units.
"""

from dataclasses import dataclass
from itertools import combinations, product
import math
import random
from types import MappingProxyType
from time import perf_counter

import numpy as np

from . import _vector

from .math import (
    color_distance,
    oklab_to_oklch,
    relative_luminance,
    srgb_to_oklab,
)


class InvalidConfiguration(ValueError):
    """The requested problem is malformed."""


class IncompatibleConstraints(ValueError):
    """A contradiction is provable without searching candidate pools."""


class SearchExhausted(RuntimeError):
    """The finite candidate or search budget was exhausted, not a proof of infeasibility."""

    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


@dataclass(frozen=True)
class ColorScope:
    lightness: tuple[float, float] = (0.0, 1.0)
    chroma: tuple[float, float] = (0.0, 0.4)
    hue: tuple[float, float] = (0.0, 360.0)
    # Proposal settings only; final quantized colors still obey the absolute scope.
    gamut_aware: bool = False
    relative_chroma: tuple[float, float] | None = None


@dataclass(frozen=True)
class ColorRole:
    scope: str
    count: int = 1
    fixed: tuple[tuple[int, int, int], ...] | None = None


@dataclass(frozen=True)
class Contrast:
    first: str | None = None
    second: str | None = None
    min_ratio: float = 1.0
    lighter: str | None = None
    darker: str | None = None


@dataclass(frozen=True)
class ColorDistance:
    first: str | None = None
    second: str | None = None
    min_distance: float = 0.0
    within: str | None = None


@dataclass(frozen=True)
class SearchBudget:
    candidate_pool_size: int = 256
    generation_attempts: int = 4096
    search_steps: int = 50000
    pool_retries: int = 3
    candidate_batch_size: int = 512


@dataclass(frozen=True)
class Measurement:
    constraint_index: int
    first: tuple[str, int]
    second: tuple[str, int]
    value: float
    passed: bool


@dataclass(frozen=True)
class Diagnostics:
    pool_attempts: int
    generated: int
    rejected_gamut: int
    rejected_scope: int
    search_steps: int
    backtracks: int
    candidate_seconds: float | None = None
    search_seconds: float | None = None
    validation_seconds: float | None = None


@dataclass(frozen=True)
class PaletteResult:
    colors: object
    measurements: tuple[Measurement, ...]
    diagnostics: Diagnostics


@dataclass(frozen=True)
class _Candidate:
    rgb: tuple[int, int, int]
    lab: tuple[float, float, float]
    luminance: float


def _candidate(rgb):
    normalized = tuple(c / 255 for c in rgb)
    return _Candidate(rgb, srgb_to_oklab(normalized), relative_luminance(normalized))


def scope_contains(scope, rgb):
    """Test a final 8-bit RGB against a scope; hue is undefined for grays."""
    lightness, chroma, hue = oklab_to_oklch(_candidate(rgb).lab)
    lo, hi = scope.hue
    full_hue = (lo, hi) == (0, 360)
    lo, hi = lo % 360, hi % 360
    hue_ok = chroma <= 1e-7 or full_hue or (lo <= hue <= hi if lo <= hi else hue >= lo or hue <= hi)
    return scope.lightness[0] - 1e-7 <= lightness <= scope.lightness[1] + 1e-7 and scope.chroma[0] - 1e-7 <= chroma <= scope.chroma[1] + 1e-7 and hue_ok


def _validate(scopes, roles, constraints, budget):
    if not scopes or not roles:
        raise InvalidConfiguration("At least one scope and role are required")
    for name, scope in scopes.items():
        if not isinstance(name, str) or not name or not isinstance(scope, ColorScope):
            raise InvalidConfiguration("Invalid scope")
        for interval, maximum in ((scope.lightness, 1), (scope.chroma, math.inf), (scope.hue, 360)):
            if len(interval) != 2 or any(not math.isfinite(v) or v < 0 or v > maximum for v in interval):
                raise InvalidConfiguration(f"Invalid scope range: {name}")
        if type(scope.gamut_aware) is not bool:
            raise InvalidConfiguration(f"Invalid gamut-aware option: {name}")
        if scope.relative_chroma is not None:
            r = scope.relative_chroma
            if (not scope.gamut_aware or len(r) != 2 or
                    not all(math.isfinite(v) for v in r) or not 0 <= r[0] <= r[1] <= 1):
                raise InvalidConfiguration(f"Invalid relative chroma: {name}")
        if scope.lightness[0] > scope.lightness[1] or scope.chroma[0] > scope.chroma[1]:
            raise InvalidConfiguration(f"Reversed scope range: {name}")
    for name, role in roles.items():
        if not isinstance(name, str) or not name or not isinstance(role, ColorRole) or role.scope not in scopes or type(role.count) is not int or role.count < 1:
            raise InvalidConfiguration(f"Invalid role: {name}")
        if role.fixed is not None:
            if len(role.fixed) != role.count:
                raise InvalidConfiguration(f"Fixed color count mismatch: {name}")
            for rgb in role.fixed:
                if len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
                    raise InvalidConfiguration(f"Invalid fixed RGB: {name}")
                if not scope_contains(scopes[role.scope], rgb):
                    raise IncompatibleConstraints(f"Fixed color outside scope: {name}")
    for value in (budget.candidate_pool_size, budget.generation_attempts, budget.search_steps, budget.candidate_batch_size):
        if type(value) is not int or value < 1:
            raise InvalidConfiguration("Budgets must be positive integers")
    if type(budget.pool_retries) is not int or budget.pool_retries < 0:
        raise InvalidConfiguration("Pool retries must be a nonnegative integer")
    for constraint in constraints:
        if isinstance(constraint, Contrast):
            directional = constraint.lighter is not None or constraint.darker is not None
            names = (constraint.lighter, constraint.darker) if directional else (constraint.first, constraint.second)
            if directional and (constraint.first is not None or constraint.second is not None):
                raise InvalidConfiguration("Use either directional or unordered contrast")
            if not math.isfinite(constraint.min_ratio) or not 1 <= constraint.min_ratio <= 21:
                raise InvalidConfiguration("Invalid contrast ratio")
            if directional and names[0] == names[1] and names[0] is not None and constraint.min_ratio > 1:
                raise IncompatibleConstraints("A role cannot be lighter than itself at this ratio")
        elif isinstance(constraint, ColorDistance):
            names = (constraint.within,) if constraint.within is not None else (constraint.first, constraint.second)
            if constraint.within is not None and (constraint.first is not None or constraint.second is not None):
                raise InvalidConfiguration("Use either within or between distance")
            if not math.isfinite(constraint.min_distance) or constraint.min_distance < 0:
                raise InvalidConfiguration("Invalid color distance")
        else:
            raise InvalidConfiguration("Unknown constraint")
        if any(name not in roles for name in names):
            raise InvalidConfiguration("Constraint references an unknown role")
        if len(names) == 2 and names[0] == names[1] and ((isinstance(constraint, ColorDistance) and constraint.min_distance > 0) or (isinstance(constraint, Contrast) and constraint.min_ratio > 1)):
            raise IncompatibleConstraints("A between-role constraint includes a color paired with itself")


def _pairs(constraint, roles):
    if isinstance(constraint, ColorDistance) and constraint.within is not None:
        return combinations(((constraint.within, i) for i in range(roles[constraint.within].count)), 2)
    a, b = ((constraint.lighter, constraint.darker) if isinstance(constraint, Contrast) and constraint.lighter is not None else (constraint.first, constraint.second))
    return product(((a, i) for i in range(roles[a].count)), ((b, i) for i in range(roles[b].count)))


def _measure(constraint, a, b):
    if isinstance(constraint, Contrast):
        ratio = (max(a.luminance, b.luminance) + 0.05) / (min(a.luminance, b.luminance) + 0.05)
        return ratio, ratio >= constraint.min_ratio and (constraint.lighter is None or a.luminance >= b.luminance)
    distance = color_distance(a.lab, b.lab)
    return distance, distance >= constraint.min_distance


def validate_palette(colors, roles, scopes, constraints):
    """Independently validate configuration and measure final 8-bit colors."""
    constraints = tuple(constraints)
    _validate(scopes, roles, constraints, SearchBudget())
    unexpected = set(colors) - set(roles)
    if unexpected:
        raise InvalidConfiguration(f"Unexpected palette roles: {sorted(unexpected)}")
    candidates = {}
    for name, role in roles.items():
        if name not in colors or len(colors[name]) != role.count:
            raise InvalidConfiguration(f"Missing or incorrect color count: {name}")
        for i, rgb in enumerate(colors[name]):
            if len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb) or not scope_contains(scopes[role.scope], rgb):
                raise InvalidConfiguration(f"Invalid final color: {name}")
            if role.fixed is not None and rgb != role.fixed[i]:
                raise InvalidConfiguration(f"Fixed color changed: {name}")
            candidates[name, i] = _candidate(rgb)
    return tuple(Measurement(index, a, b, * _measure(constraint, candidates[a], candidates[b])) for index, constraint in enumerate(constraints) for a, b in _pairs(constraint, roles))


@dataclass(frozen=True)
class _Pool:
    rgb: np.ndarray
    lab: np.ndarray
    luminance: np.ndarray


def _sample_lch(scope, rng, size):
    """Draw proposals, preserving the legacy RNG layout for absolute scopes."""
    lo, hi = scope.hue
    span = (hi - lo) % 360 if (lo, hi) != (0, 360) else 360
    lch = rng.random((size, 3))
    lch[:, 0] = scope.lightness[0] + lch[:, 0] * (scope.lightness[1] - scope.lightness[0])
    lch[:, 2] = (lo + lch[:, 2] * span) % 360
    lower, upper = scope.chroma
    if scope.gamut_aware:
        maximum = _vector.max_srgb_chroma(lch[:, 0], lch[:, 2])
        if scope.relative_chroma is not None:
            rlo, rhi = scope.relative_chroma
            lch[:, 1] = maximum * (rlo + lch[:, 1] * (rhi - rlo))
            return lch
        # If a custom lower bound is unattainable, retain it and let the
        # existing gamut check reject the proposal rather than violate scope.
        upper = np.maximum(lower, np.minimum(upper, maximum))
    lch[:, 1] = lower + lch[:, 1] * (upper - lower)
    return lch


def _generate_pool(scope, rng, budget, totals):
    """Generate ordered candidates, retaining independently sampled duplicate RGBs."""
    rgb_parts, lab_parts, luminance_parts = [], [], []
    accepted = 0
    attempts = 0
    while accepted < budget.candidate_pool_size and attempts < budget.generation_attempts:
        size = min(
            budget.candidate_batch_size,
            budget.generation_attempts - attempts,
        )
        lch = _sample_lch(scope, rng, size)
        attempts += size
        totals["generated"] += size
        linear = _vector.oklch_to_linear(lch)
        gamut = _vector.linear_gamut_mask(linear)
        totals["rejected_gamut"] += int(size - np.count_nonzero(gamut))
        rgb = _vector.linear_to_quantized(linear[gamut])
        lab, quantized_lch, luminance = _vector.quantized_properties(rgb)
        valid = _vector.scope_mask(scope, quantized_lch)
        totals["rejected_scope"] += int(len(rgb) - np.count_nonzero(valid))
        indices = np.flatnonzero(valid)[:budget.candidate_pool_size - accepted]
        rgb_parts.append(rgb[indices])
        lab_parts.append(lab[indices])
        luminance_parts.append(luminance[indices])
        accepted += len(indices)
    if not rgb_parts:
        return _Pool(np.empty((0, 3), dtype=np.uint8), np.empty((0, 3)), np.empty(0))
    return _Pool(np.concatenate(rgb_parts), np.concatenate(lab_parts), np.concatenate(luminance_parts))


def _filter_domain(constraint, candidate, pool, domain, forward):
    luminance = pool.luminance[domain]
    if isinstance(constraint, Contrast):
        ratio = (np.maximum(candidate.luminance, luminance) + 0.05) / (np.minimum(candidate.luminance, luminance) + 0.05)
        valid = ratio >= constraint.min_ratio
        if constraint.lighter is not None:
            valid &= candidate.luminance >= luminance if forward else luminance >= candidate.luminance
    else:
        valid = np.linalg.norm(pool.lab[domain] - candidate.lab, axis=1) >= constraint.min_distance
    return domain[valid]


def generate_palette(*, seed, scopes, roles, constraints=(), budget=SearchBudget(), instrumentation=False):
    constraints = tuple(constraints)
    _validate(scopes, roles, constraints, budget)
    # Python's seed handling supports None, integers, floats, strings and bytes.
    seed_rng = random.Random(seed)
    candidate_rng = np.random.default_rng(seed_rng.getrandbits(128))
    search_rng = np.random.default_rng(seed_rng.getrandbits(128))
    totals = dict(pool_attempts=0, generated=0, rejected_gamut=0, rejected_scope=0, search_steps=0, backtracks=0)
    times = dict(candidate_seconds=0.0, search_seconds=0.0, validation_seconds=0.0) if instrumentation else {}
    variables = tuple((name, i) for name, role in roles.items() for i in range(role.count))
    edges = {v: [] for v in variables}
    fixed = {(name, i): _candidate(rgb) for name, role in roles.items() if role.fixed is not None for i, rgb in enumerate(role.fixed)}
    for constraint in constraints:
        for a, b in _pairs(constraint, roles):
            edges[a].append((b, constraint, True))
            if a != b:
                edges[b].append((a, constraint, False))
            if a in fixed and b in fixed and not _measure(constraint, fixed[a], fixed[b])[1]:
                raise IncompatibleConstraints("Fixed colors violate a constraint")
    for _ in range(budget.pool_retries + 1):
        totals["pool_attempts"] += 1
        started = perf_counter() if instrumentation else 0.0
        pools = {
            name: _generate_pool(scopes[name], candidate_rng, budget, totals)
            for name in dict.fromkeys(role.scope for role in roles.values() if role.fixed is None)
        }
        if instrumentation:
            times["candidate_seconds"] += perf_counter() - started
        started = perf_counter() if instrumentation else 0.0
        # Fixed values do not consume generated candidate indices.
        fixed_pools = {
            v: _Pool(np.array([c.rgb], dtype=np.uint8), np.array([c.lab]), np.array([c.luminance]))
            for v, c in fixed.items()
        }
        variable_pools = {v: fixed_pools[v] if v in fixed else pools[roles[v[0]].scope] for v in variables}
        domains = {v: np.arange(len(variable_pools[v].rgb)) for v in variables}
        counts = {
            name: sum(roles[v[0]].scope == name and v not in fixed for v in variables)
            for name in pools
        }

        def search(assigned, remaining):
            if not remaining:
                return assigned
            if totals["search_steps"] >= budget.search_steps:
                return None
            variable = min(remaining, key=lambda v: len(remaining[v]))
            choices = search_rng.permutation(remaining[variable])
            pool = variable_pools[variable]
            for index in choices:
                if totals["search_steps"] >= budget.search_steps:
                    break
                totals["search_steps"] += 1
                candidate = _Candidate(tuple(int(c) for c in pool.rgb[index]), tuple(pool.lab[index]), float(pool.luminance[index]))
                if any(other == variable and not _measure(con, candidate, candidate)[1] for other, con, _ in edges[variable]):
                    continue
                next_domains = dict(remaining)
                del next_domains[variable]
                if variable not in fixed:
                    for other in next_domains:
                        if other not in fixed and roles[other[0]].scope == roles[variable[0]].scope:
                            next_domains[other] = next_domains[other][next_domains[other] != index]
                if any(len(domain) == 0 for domain in next_domains.values()):
                    totals["backtracks"] += 1
                    continue
                for other, con, forward in edges[variable]:
                    if other in next_domains:
                        next_domains[other] = _filter_domain(con, candidate, variable_pools[other], next_domains[other], forward)
                        if not len(next_domains[other]):
                            break
                else:
                    result = search({**assigned, variable: candidate}, next_domains)
                    if result is not None:
                        return result
                totals["backtracks"] += 1
            return None

        result = None if any(len(pools[name].rgb) < count for name, count in counts.items()) else search({}, domains)
        if instrumentation:
            times["search_seconds"] += perf_counter() - started
        if result is not None:
            colors = {name: tuple(result[name, i].rgb for i in range(role.count)) for name, role in roles.items()}
            started = perf_counter() if instrumentation else 0.0
            measurements = validate_palette(colors, roles, scopes, constraints)
            if instrumentation:
                times["validation_seconds"] += perf_counter() - started
            if not all(m.passed for m in measurements):
                raise RuntimeError("Internal palette validation failed")
            return PaletteResult(MappingProxyType(colors), measurements, Diagnostics(**totals, **times))
        if totals["search_steps"] >= budget.search_steps:
            break
    raise SearchExhausted("No solution found within the configured budgets", Diagnostics(**totals, **times))
