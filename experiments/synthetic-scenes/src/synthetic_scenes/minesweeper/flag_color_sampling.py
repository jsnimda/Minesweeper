"""Inventory-based ordinary flags and transitional compound-flag helpers."""

from bisect import bisect_left, bisect_right
from colorsys import rgb_to_hls
from collections.abc import Iterable
from random import Random

from .color_sampling import contrast_ratio, foreground_colors, limit_foreground_luminance, relative_luminance
from .color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color, perturb_palette
from .contrast import feasible_luminance_ranges, minimum_contrast
from .digit_color_sampling import (
    DigitColorAdaptationError, _feasible_lightness_regions, _lightness_transitions,
    _quantized_hls, _sample_interval, adapt_digit_color,
)
from .flag_palettes import CONVENTIONAL_FLAG_PALETTES


FLAG_COLOR_MODE_WEIGHTS = {'conventional': 0.40, 'monochrome': 0.30, 'two_color': 0.30}
OUTLINE_FLAG_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'custom': 0.50}

# Sampling-only variants; renderer palettes in flag_palettes remain unchanged.
DARK_CONVENTIONAL_FLAG_PALETTES = (
    ('#982b35', '#202020'), ('#92232d', '#304f70'), ('#952a24', '#61221e'),
    ('#982638', '#343b42'), ('#8d2020', '#202020'), ('#942525', '#202020'),
    ('#932e36', '#202020'),
)
LIGHT_CONVENTIONAL_FLAG_PALETTES = (
    ('#f8b4b4', '#eeeeee'), ('#f5b8bb', '#a9d2fa'), ('#f5bab4', '#e9dfe5'),
    ('#f2b6c3', '#dfe3e8'), ('#f3b0b0', '#eeeeee'), ('#f6b5b5', '#eeeeee'),
    ('#f1b6ba', '#eeeeee'),
)
DARK_CONVENTIONAL_FLAG_INKS = tuple(dict.fromkeys(
    (*(ink for _, ink in DARK_CONVENTIONAL_FLAG_PALETTES), '#333333')
))
LIGHT_CONVENTIONAL_FLAG_INKS = tuple(dict.fromkeys(ink for _, ink in LIGHT_CONVENTIONAL_FLAG_PALETTES))
FLAG_COLOR_RELATIONSHIP_WEIGHTS = {'monochrome': 0.25, 'related': 0.25, 'independent': 0.50}
FLAG_SATURATION_WEIGHTS = {'neutral': 0.20, 'muted': 0.30, 'colorful': 0.50}
FLAG_SATURATION_RANGES = {'neutral': (0.00, 0.12), 'muted': (0.12, 0.45), 'colorful': (0.45, 1.00)}
FLAG_MIN_CONTRAST = 2.5
FLAG_INTERNAL_MIN_CONTRAST = 1.5
FLAG_PAIR_ATTEMPTS = 64
FLAG_LIGHTNESS_ATTEMPTS = 24
FLAG_DESIGNS = (None, 'classic', 'triangular', 'rectangular', 'swallowtail', 'waving', 'outline')


class FlagColorSamplingError(DigitColorAdaptationError):
    """A flag color request cannot meet the required contrast constraints."""



# Legacy constrained helpers below remain in use by the Windows 7 compound path.
def _additional_constraints(additional_constraints):
    """Normalize immutable (background intervals, minimum contrast) groups."""
    if additional_constraints is None:
        return ()
    try:
        groups = tuple(additional_constraints)
    except TypeError as exc:
        raise ValueError('Expected additional contrast constraint groups') from exc
    result = []
    for group in groups:
        if not isinstance(group, (tuple, list)) or len(group) != 2:
            raise ValueError('Each additional constraint must contain spans and a threshold')
        try:
            spans = tuple(tuple(interval) for interval in group[0])
        except TypeError as exc:
            raise ValueError('Expected background intervals in each constraint') from exc
        # The contrast utility validates intervals and the threshold.
        feasible_luminance_ranges(spans, group[1])
        result.append((spans, group[1]))
    return tuple(result)


def _satisfies(color, spans, additional_constraints):
    return (minimum_contrast(color, spans) >= FLAG_MIN_CONTRAST
            and all(minimum_contrast(color, group) >= threshold for group, threshold in additional_constraints))


def _inputs(background_spans, design, additional_constraints=()):
    if design not in FLAG_DESIGNS:
        raise ValueError(f'Unknown flag design: {design}')
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected background intervals') from exc
    feasible = feasible_luminance_ranges(spans, FLAG_MIN_CONTRAST)
    if not feasible:
        raise FlagColorSamplingError('No feasible foreground luminance range')
    for group, threshold in additional_constraints:
        feasible = _intersection(feasible, feasible_luminance_ranges(group, threshold))
        if not feasible:
            raise FlagColorSamplingError('No feasible foreground luminance range after additional constraints')
    return spans, feasible


def _weighted(rng, weights):
    return rng.choices(tuple(weights), weights=tuple(weights.values()), k=1)[0]


def _path_candidates(color, spans, additional_constraints=()):
    """List valid quantized HLS colors with distance to their lightness regions."""
    channels = tuple(value / 255 for value in bytes.fromhex(color[1:]))
    hue, original, saturation = rgb_to_hls(*channels)
    points = _lightness_transitions(hue, saturation)
    candidates = {}
    for lower, upper in zip(points, points[1:]):
        middle = (lower + upper) / 2
        candidate = _quantized_hls(hue, middle, saturation)
        distance = max(lower - original, original - upper, 0.0)
        if _satisfies(candidate, spans, additional_constraints):
            candidates[candidate] = min(candidates.get(candidate, float('inf')), distance)
    for point in points:
        candidate = _quantized_hls(hue, point, saturation)
        if _satisfies(candidate, spans, additional_constraints):
            candidates[candidate] = min(candidates.get(candidate, float('inf')), abs(point - original))
    if _satisfies(color, spans, additional_constraints):
        candidates[color] = 0.0
    return [(distance, candidate, relative_luminance(candidate)) for candidate, distance in candidates.items()]


def _adapt_single(color, spans, constraints):
    # Also validates the input color, even when no candidate is feasible.
    if _satisfies(color, spans, constraints):
        return color
    candidates = _path_candidates(color, spans, constraints)
    if not candidates:
        raise FlagColorSamplingError('No valid quantized color along a flag HLS path')
    return min(candidates, key=lambda item: (item[0], item[2], item[1]))[1]


def adapt_flag_colors(fill: str, ink: str, background_spans: Iterable[tuple[float, float]], *,
                      design: str | None = None, additional_constraints=()) -> dict[str, str]:
    """Adapt conventional roles; outline returns only flag_ink.

    Joint search minimizes total HLS lightness-region distance. Equal costs
    prefer unchanged components, then darker fill and ink and lexical RGB.
    """
    constraints = _additional_constraints(additional_constraints)
    spans, _ = _inputs(background_spans, design, constraints)
    try:
        if design == 'outline':
            if not constraints:
                return {'flag_ink': adapt_digit_color(ink, spans, FLAG_MIN_CONTRAST)}
            return {'flag_ink': _adapt_single(ink, spans, constraints)}
        # Validate both strings before interpreting monochrome equality.
        minimum_contrast(fill, spans)
        minimum_contrast(ink, spans)
        monochrome = fill.lower() == ink.lower()
        if monochrome:
            if _satisfies(fill, spans, constraints) and _satisfies(ink, spans, constraints):
                return {'flag_fill': fill, 'flag_ink': ink}
            adapted = (_adapt_single(fill, spans, constraints) if constraints
                       else adapt_digit_color(fill, spans, FLAG_MIN_CONTRAST))
            return {'flag_fill': adapted, 'flag_ink': adapted}
        if _satisfies(fill, spans, constraints) and _satisfies(ink, spans, constraints) and (
            contrast_ratio(fill, ink) >= FLAG_INTERNAL_MIN_CONTRAST
        ):
            return {'flag_fill': fill, 'flag_ink': ink}
        fills = _path_candidates(fill, spans, constraints)
        inks = _path_candidates(ink, spans, constraints)
        if not fills or not inks:
            raise FlagColorSamplingError('No valid quantized color along a flag HLS path')
        inks.sort(key=lambda item: item[2])
        luminances = [item[2] for item in inks]
        def ink_key(item):
            distance, candidate, luminance = item
            return distance, candidate != ink, luminance, candidate
        prefix, suffix = [], [None] * len(inks)
        best = None
        for item in inks:
            best = item if best is None or ink_key(item) < ink_key(best) else best
            prefix.append(best)
        best = None
        for index in range(len(inks) - 1, -1, -1):
            item = inks[index]
            best = item if best is None or ink_key(item) < ink_key(best) else best
            suffix[index] = best
        choices = []
        for fill_distance, fill_color, fill_y in fills:
            internal = feasible_luminance_ranges(((fill_y, fill_y),), FLAG_INTERNAL_MIN_CONTRAST)
            for lower, upper in internal:
                lo, hi = bisect_left(luminances, lower), bisect_right(luminances, upper)
                if lo >= hi:
                    continue
                # Feasible internal ranges touch 0 or 1, so prefix/suffix minima apply.
                ink_option = prefix[hi - 1] if lower == 0 else suffix[lo]
                ink_distance, ink_color, ink_y = ink_option
                if contrast_ratio(fill_color, ink_color) >= FLAG_INTERNAL_MIN_CONTRAST:
                    key = (fill_distance + ink_distance, (fill_color != fill) + (ink_color != ink),
                           fill_y, ink_y, fill_color, ink_color)
                    choices.append((key, fill_color, ink_color))
        if not choices:
            raise FlagColorSamplingError('No compatible two-color flag on the fixed HLS paths')
        _, fill_color, ink_color = min(choices)
        return {'flag_fill': fill_color, 'flag_ink': ink_color}
    except FlagColorSamplingError:
        raise
    except DigitColorAdaptationError as exc:
        raise FlagColorSamplingError(str(exc)) from exc


def sample_conventional_flag_colors(background_spans, rng: Random, *, design: str | None = None,
                                    additional_constraints=()):
    """Choose a production pair uniformly; outline adapts only the ink."""
    constraints = _additional_constraints(additional_constraints)
    spans, _ = _inputs(background_spans, design, constraints)
    fill, ink = rng.choice(CONVENTIONAL_FLAG_PALETTES)
    return adapt_flag_colors(fill, ink, spans, design=design, additional_constraints=constraints)


def _intersection(first, second):
    result = []
    for a, b in first:
        for c, d in second:
            lo, hi = max(a, c), min(b, d)
            if lo <= hi:
                result.append((lo, hi))
    return tuple(sorted(result))


def _sample_foreground(rng, spans, feasible, hue, category, internal_color=None, additional_constraints=()):
    saturation = rng.uniform(*FLAG_SATURATION_RANGES[category])
    regions = _feasible_lightness_regions(hue, saturation, feasible)
    for _ in range(FLAG_LIGHTNESS_ATTEMPTS):
        candidate = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
        if _satisfies(candidate, spans, additional_constraints) and (
            internal_color is None or contrast_ratio(candidate, internal_color) >= FLAG_INTERNAL_MIN_CONTRAST
        ):
            return candidate
    raise FlagColorSamplingError('Could not sample a valid quantized flag color')


def sample_generated_flag_colors(background_spans, rng: Random, *, design: str | None = None,
                                 relationship: str | None = None, fill_saturation_category: str | None = None,
                                 ink_saturation_category: str | None = None, additional_constraints=()):
    """Generate monochrome, related-hue or independent filled flags."""
    constraints = _additional_constraints(additional_constraints)
    spans, feasible = _inputs(background_spans, design, constraints)
    for category in (fill_saturation_category, ink_saturation_category):
        if category is not None and category not in FLAG_SATURATION_RANGES:
            raise ValueError(f'Unknown flag saturation category: {category}')
    if design != 'outline':
        relationship = _weighted(rng, FLAG_COLOR_RELATIONSHIP_WEIGHTS) if relationship is None else relationship
        if relationship not in FLAG_COLOR_RELATIONSHIP_WEIGHTS:
            raise ValueError(f'Unknown flag color relationship: {relationship}')
    def sample(*args):
        if constraints:
            return _sample_foreground(*args, additional_constraints=constraints)
        return _sample_foreground(*args)
    for _ in range(FLAG_PAIR_ATTEMPTS):
        try:
            if design == 'outline':
                category = ink_saturation_category or _weighted(rng, FLAG_SATURATION_WEIGHTS)
                ink = sample(rng, spans, feasible, rng.random(), category)
                return {'flag_ink': ink}
            fill_category = fill_saturation_category or _weighted(rng, FLAG_SATURATION_WEIGHTS)
            hue = rng.random()
            fill = sample(rng, spans, feasible, hue, fill_category)
            if relationship == 'monochrome':
                return {'flag_fill': fill, 'flag_ink': fill}
            internal = feasible_luminance_ranges(((relative_luminance(fill),) * 2,), FLAG_INTERNAL_MIN_CONTRAST)
            combined = _intersection(feasible, internal)
            if not combined:
                continue
            ink_category = ink_saturation_category or _weighted(rng, FLAG_SATURATION_WEIGHTS)
            ink_hue = hue if relationship == 'related' else rng.random()
            ink = sample(rng, spans, combined, ink_hue, ink_category, fill)
            return {'flag_fill': fill, 'flag_ink': ink}
        except FlagColorSamplingError:
            continue
    raise FlagColorSamplingError('Could not sample a compatible flag color relationship')


def flagged_surface_color(style: str, covered_color: str, *, resolved_palette: dict | None = None) -> str:
    """Use the renderer-resolved Microsoft flag center, or the covered primary."""
    if style == 'microsoft':
        if resolved_palette is not None:
            return resolved_palette['flag_center']
        from .styles.microsoft import FLAG_DEFAULT
        return FLAG_DEFAULT[0]
    return covered_color


def sample_flag_colors(flagged_color: str, rng: Random, *, design: str | None = None) -> dict[str, str]:
    """Sample consumed flag roles for the finalized primary flagged face."""
    if design not in FLAG_DESIGNS:
        raise ValueError(f'Unknown flag design: {design}')
    inventory = foreground_colors(flagged_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    if design == 'outline':
        mode = _weighted(rng, OUTLINE_FLAG_COLOR_MODE_WEIGHTS)
        if mode == 'conventional':
            choices = LIGHT_CONVENTIONAL_FLAG_INKS if group == 'light' else DARK_CONVENTIONAL_FLAG_INKS
        else:
            choices = inventory
        ink = perturb_color(rng.choice(choices), rng)
        return {'flag_ink': limit_foreground_luminance(ink, group)}

    mode = _weighted(rng, FLAG_COLOR_MODE_WEIGHTS)
    if mode == 'monochrome':
        color = perturb_color(rng.choice(inventory), rng)
        color = limit_foreground_luminance(color, group)
        return {'flag_fill': color, 'flag_ink': color}
    if mode == 'conventional':
        pairs = LIGHT_CONVENTIONAL_FLAG_PALETTES if group == 'light' else DARK_CONVENTIONAL_FLAG_PALETTES
        pair = rng.choice(pairs)
    else:
        pair = rng.sample(inventory, 2)
    fill, ink = perturb_palette(pair, rng)
    return {'flag_fill': limit_foreground_luminance(fill, group),
            'flag_ink': limit_foreground_luminance(ink, group)}
