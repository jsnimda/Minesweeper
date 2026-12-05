"""Seeded, bounded constraint search over quantized sRGB color candidates.

Import the public objects from this module. RGB values are integer triples; hue
is measured in degrees and lightness/chroma are in OKLCH units.
"""

from dataclasses import dataclass
from itertools import combinations, product
import math
import random
from types import MappingProxyType

from .math import (
    color_distance,
    in_srgb_gamut,
    oklab_to_oklch,
    oklab_to_srgb,
    oklch_to_oklab,
    quantize_rgb,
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
    pool_size: int = 256
    generation_attempts: int = 4096
    search_steps: int = 50000
    pool_retries: int = 3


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
    duplicates: int
    search_steps: int
    backtracks: int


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
    for value in (budget.pool_size, budget.generation_attempts, budget.search_steps):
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


def generate_palette(*, seed, scopes, roles, constraints=(), budget=SearchBudget()):
    constraints = tuple(constraints)
    _validate(scopes, roles, constraints, budget)
    rng = random.Random(seed)
    totals = dict(pool_attempts=0, generated=0, rejected_gamut=0, rejected_scope=0, duplicates=0, search_steps=0, backtracks=0)
    variables = tuple((name, i) for name, role in roles.items() for i in range(role.count))
    edges = {v: [] for v in variables}
    fixed = { (name, i): _candidate(rgb) for name, role in roles.items() if role.fixed is not None for i, rgb in enumerate(role.fixed) }
    for constraint in constraints:
        for a, b in _pairs(constraint, roles):
            edges[a].append((b, constraint, True))
            if a != b:
                edges[b].append((a, constraint, False))
            if a in fixed and b in fixed and not _measure(constraint, fixed[a], fixed[b])[1]:
                raise IncompatibleConstraints("Fixed colors violate a constraint")
    for _ in range(budget.pool_retries + 1):
        totals["pool_attempts"] += 1
        pools = {}
        for name in dict.fromkeys(role.scope for role in roles.values() if role.fixed is None):
            scope = scopes[name]
            pool, seen = [], set()
            for _ in range(budget.generation_attempts):
                if len(pool) >= budget.pool_size:
                    break
                totals["generated"] += 1
                lo, hi = scope.hue
                span = (hi - lo) % 360 if (lo, hi) != (0, 360) else 360
                hue = (lo + rng.uniform(0, span)) % 360
                lch = (rng.uniform(*scope.lightness), rng.uniform(*scope.chroma), hue)
                rgb = oklab_to_srgb(oklch_to_oklab(lch))
                if not in_srgb_gamut(rgb):
                    totals["rejected_gamut"] += 1
                    continue
                rgb = quantize_rgb(rgb)
                if not scope_contains(scope, rgb):
                    totals["rejected_scope"] += 1
                    continue
                if rgb in seen:
                    totals["duplicates"] += 1
                    continue
                seen.add(rgb)
                pool.append(_candidate(rgb))
            pools[name] = tuple(pool)
        domains = {v: (fixed[v],) if v in fixed else pools[roles[v[0]].scope] for v in variables}
        def search(assigned, remaining):
            if not remaining:
                return assigned
            if totals["search_steps"] >= budget.search_steps:
                return None
            variable = min(remaining, key=lambda v: len(remaining[v]))
            choices = list(remaining[variable])
            rng.shuffle(choices)
            for candidate in choices:
                if totals["search_steps"] >= budget.search_steps:
                    break
                totals["search_steps"] += 1
                if any(other == variable and not _measure(con, candidate, candidate)[1] for other, con, _ in edges[variable]):
                    continue
                next_domains = dict(remaining)
                del next_domains[variable]
                for other, con, forward in edges[variable]:
                    if other in next_domains:
                        next_domains[other] = tuple(c for c in next_domains[other] if _measure(con, candidate, c)[1]) if forward else tuple(c for c in next_domains[other] if _measure(con, c, candidate)[1])
                        if not next_domains[other]:
                            break
                else:
                    result = search({**assigned, variable: candidate}, next_domains)
                    if result is not None:
                        return result
                totals["backtracks"] += 1
            return None
        result = search({}, domains)
        if result is not None:
            colors = {name: tuple(result[name, i].rgb for i in range(role.count)) for name, role in roles.items()}
            measurements = validate_palette(colors, roles, scopes, constraints)
            if not all(m.passed for m in measurements):
                raise RuntimeError("Internal palette validation failed")
            return PaletteResult(MappingProxyType(colors), measurements, Diagnostics(**totals))
        if totals["search_steps"] >= budget.search_steps:
            break
    raise SearchExhausted("No solution found within the configured budgets", Diagnostics(**totals))
