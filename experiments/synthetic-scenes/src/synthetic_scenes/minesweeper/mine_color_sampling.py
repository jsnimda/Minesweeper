"""Contrast-aware body sampling for ordinary revealed mines."""

from colorsys import rgb_to_hls
from collections.abc import Iterable
from random import Random

from .contrast import _gradient_span, feasible_luminance_ranges, minimum_contrast
from .digit_color_sampling import (
    DigitColorAdaptationError, _feasible_lightness_regions, _lightness_transitions,
    _quantized_hls, _sample_interval,
)
from .mine_colors import CONVENTIONAL_MINE_COLORS, flower_petal_edge, legacy_metal_colors, shaded_mine_colors


MINE_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'generated': 0.50}
MINE_SATURATION_WEIGHTS = {'neutral': 0.20, 'muted': 0.30, 'colorful': 0.50}
MINE_SATURATION_RANGES = {'neutral': (0.00, 0.12), 'muted': (0.12, 0.45), 'colorful': (0.45, 1.00)}
MINE_MIN_CONTRAST = 2.5
MINE_COLOR_ATTEMPTS = 64
MINE_LIGHTNESS_ATTEMPTS = 24
MINE_DESIGNS = ('naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower')
MINE_STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


class MineColorSamplingError(DigitColorAdaptationError):
    """A requested mine color cannot satisfy structural surface contrast."""


def _validate_design(design, style, variant):
    if design is not None and design not in MINE_DESIGNS:
        raise ValueError(f'Unknown mine design: {design}')
    if style is not None and style not in MINE_STYLES:
        raise ValueError(f'Unknown mine style: {style}')
    if variant not in ('classic', 'flower') or (variant == 'flower' and style != 'windows7'):
        raise ValueError('Invalid legacy mine variant for style')
    if design is None and style is None:
        raise ValueError('A style is required for a legacy mine')


def structural_mine_spans(body: str, *, design: str | None = None, style: str | None = None,
                          variant: str = 'classic') -> tuple[tuple[float, float], ...]:
    """Return body and structural luminance ranges, excluding decorative details."""
    from .color_sampling import relative_luminance

    _validate_design(design, style, variant)
    luminance = relative_luminance(body)
    spans = [(luminance, luminance)]
    if design == 'flower' or (design is None and style == 'windows7' and variant == 'flower'):
        edge = relative_luminance(flower_petal_edge(body))
        spans.append((edge, edge))
    elif design == 'shaded':
        spans.append(_gradient_span(*shaded_mine_colors(body)))
    elif design is None and style == 'windows7':
        spikes, gradient = legacy_metal_colors(body)
        spike = relative_luminance(spikes)
        spans.extend(((spike, spike), _gradient_span(*gradient)))
    return tuple(spans)


def mine_color_is_valid(body: str, background_spans: Iterable[tuple[float, float]], *,
                        design: str | None = None, style: str | None = None, variant: str = 'classic') -> bool:
    """Validate all structural intervals against each revealed background."""
    spans = tuple(background_spans)
    # Validate background intervals using the generic contrast utility.
    minimum_contrast(body, spans)
    surfaces = structural_mine_spans(body, design=design, style=style, variant=variant)
    # Contrast is symmetric; feasible foreground ranges encode the full
    # background constraint and must contain every structural interval.
    feasible = feasible_luminance_ranges(spans, MINE_MIN_CONTRAST)
    return all(any(a <= lower and upper <= b for a, b in feasible) for lower, upper in surfaces)


def _inputs(background_spans, design, style, variant):
    _validate_design(design, style, variant)
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected background intervals') from exc
    feasible = feasible_luminance_ranges(spans, MINE_MIN_CONTRAST)
    if not feasible:
        raise MineColorSamplingError('No feasible foreground luminance range')
    return spans, feasible


def adapt_mine_color(color: str, background_spans: Iterable[tuple[float, float]], *,
                     design: str | None = None, style: str | None = None, variant: str = 'classic') -> str:
    """Adapt along the fixed-HLS path, minimizing quantized-region lightness distance.

    Equal distances prefer the darker lightness region, then lexical RGB order.
    RGB quantization can slightly alter hue and saturation.
    """
    spans, _ = _inputs(background_spans, design, style, variant)
    if mine_color_is_valid(color, spans, design=design, style=style, variant=variant):
        return color
    channels = tuple(value / 255 for value in bytes.fromhex(color[1:]))
    hue, original, saturation = rgb_to_hls(*channels)
    points = _lightness_transitions(hue, saturation)
    candidates = []
    def consider(lightness, distance, lower):
        candidate = _quantized_hls(hue, lightness, saturation)
        if mine_color_is_valid(candidate, spans, design=design, style=style, variant=variant):
            candidates.append((distance, lower, candidate))
    for point in points:
        consider(point, abs(point - original), point)
    for lower, upper in zip(points, points[1:]):
        consider((lower + upper) / 2, max(lower - original, original - upper, 0.0), lower)
    if not candidates:
        raise MineColorSamplingError('No structurally valid quantized color along the fixed HLS path')
    return min(candidates)[2]


def sample_conventional_mine_color(background_spans, rng: Random, *, design: str | None = None,
                                   style: str | None = None, variant: str = 'classic') -> str:
    spans, _ = _inputs(background_spans, design, style, variant)
    return adapt_mine_color(rng.choice(CONVENTIONAL_MINE_COLORS), spans, design=design, style=style, variant=variant)


def sample_generated_mine_color(background_spans, rng: Random, *, design: str | None = None,
                                style: str | None = None, variant: str = 'classic',
                                saturation_category: str | None = None) -> str:
    spans, feasible = _inputs(background_spans, design, style, variant)
    category = (rng.choices(tuple(MINE_SATURATION_WEIGHTS), weights=tuple(MINE_SATURATION_WEIGHTS.values()), k=1)[0]
                if saturation_category is None else saturation_category)
    if category not in MINE_SATURATION_RANGES:
        raise ValueError(f'Unknown mine saturation category: {category}')
    for _ in range(MINE_COLOR_ATTEMPTS):
        saturation = rng.uniform(*MINE_SATURATION_RANGES[category])
        hue = rng.random()
        regions = _feasible_lightness_regions(hue, saturation, feasible)
        for _ in range(MINE_LIGHTNESS_ATTEMPTS):
            candidate = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
            if mine_color_is_valid(candidate, spans, design=design, style=style, variant=variant):
                return candidate
    raise MineColorSamplingError('Could not sample a structurally valid mine color')


def sample_mine_color(background_spans, rng: Random, *, design: str | None = None, style: str | None = None,
                      variant: str = 'classic', mode: str | None = None, saturation_category: str | None = None) -> str:
    if mode is None:
        mode = rng.choices(tuple(MINE_COLOR_MODE_WEIGHTS), weights=tuple(MINE_COLOR_MODE_WEIGHTS.values()), k=1)[0]
    if mode == 'conventional':
        return sample_conventional_mine_color(background_spans, rng, design=design, style=style, variant=variant)
    if mode == 'generated':
        return sample_generated_mine_color(background_spans, rng, design=design, style=style, variant=variant,
                                           saturation_category=saturation_category)
    raise ValueError(f'Unknown mine color mode: {mode}')
