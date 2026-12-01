"""Inventory-based digit sampling and shared legacy color-search helpers."""

from colorsys import hls_to_rgb, rgb_to_hls
from collections.abc import Iterable
from random import Random

from .contrast import DIGIT_MIN_CONTRAST, feasible_luminance_ranges, minimum_contrast
from .color_sampling import _encoded_luminance, foreground_colors, limit_foreground_luminance
from .color_palettes import LIGHT_COLORS
from .color_perturbation import perturb_color, perturb_palette


DIGIT_COLOR_MODE_WEIGHTS = {"conventional": 0.40, "monochrome": 0.30, "multicolor": 0.30}
# These limits and HLS helpers remain in use by flag, mine and game-state samplers.
DIGIT_LIGHTNESS_ATTEMPTS = 24
DIGIT_COLOR_ATTEMPTS = 64

# Sampling-only palettes; the renderer's original defaults are unchanged.
DARK_CONVENTIONAL_DIGIT_PALETTES = (
    ('#0000ff', '#008000', '#982b35', '#000080', '#800000', '#15646a', '#000000', '#555555'),
    ('#174d95', '#25652c', '#982b35', '#304f70', '#800000', '#15646a', '#303030', '#555555'),
    ('#174d95', '#25652c', '#982b35', '#65338b', '#805919', '#15646a', '#424242', '#49433c'),
)
LIGHT_CONVENTIONAL_DIGIT_PALETTES = (
    ('#a9d2fa', '#bce99b', '#f8b4b4', '#c6b5f0', '#f8b4b4', '#a8e5e0', '#ffffff', '#dcdcdc'),
    ('#a8e5e0', '#bce99b', '#f8b4b4', '#a9d2fa', '#ece1d2', '#dbe8e8', '#eeeeee', '#dcdcdc'),
    ('#a9d2fa', '#bce99b', '#f8b4b4', '#c6b5f0', '#f5d678', '#a8e5e0', '#eeeeee', '#dcdcdc'),
)


class DigitColorAdaptationError(ValueError):
    """The specified surfaces cannot support the requested digit colors."""


def _quantized_hls(hue: float, lightness: float, saturation: float) -> str:
    channels = hls_to_rgb(hue, lightness, saturation)
    return '#' + bytes(round(channel * 255) for channel in channels).hex()


def _lightness_transitions(hue: float, saturation: float) -> list[float]:
    """Find all channel quantization boundaries along the fixed HLS path.

    Each RGB channel is linear in HLS lightness on either side of 0.5.
    Testing the interiors and boundaries of the resulting intervals therefore
    covers every 8-bit color on the path, including isolated tie values.
    """
    points = {0.0, 0.5, 1.0}
    for low, high in ((0.0, 0.5), (0.5, 1.0)):
        first = hls_to_rgb(hue, low, saturation)
        last = hls_to_rgb(hue, high, saturation)
        for start, end in zip(first, last):
            if end == start:
                continue
            for index in range(255):
                threshold = (index + 0.5) / 255
                if start < threshold < end:
                    points.add(low + (high - low) * (threshold - start) / (end - start))
    return sorted(points)


def adapt_digit_color(
    color: str, background_spans: Iterable[tuple[float, float]], minimum_contrast_ratio: float = DIGIT_MIN_CONTRAST,
) -> str:
    """Adapt one digit with minimum HLS lightness change, or raise ValueError.

    Already-valid strings are returned unchanged. Quantized RGB can slightly
    alter hue and saturation. Ties between equally close regions select the
    darker one; remaining ties use lexicographic RGB order. Distances are to
    the closure of each quantization region, including open rounding edges.
    """
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected background intervals') from exc
    feasible = feasible_luminance_ranges(spans, minimum_contrast_ratio)
    if minimum_contrast(color, spans) >= minimum_contrast_ratio:
        return color
    if not feasible:
        raise DigitColorAdaptationError('No feasible foreground luminance range')
    channels = tuple(channel / 255 for channel in bytes.fromhex(color[1:]))
    hue, original_lightness, saturation = rgb_to_hls(*channels)
    points = _lightness_transitions(hue, saturation)
    candidates = []

    def consider(lightness: float, distance: float, lower: float) -> None:
        candidate = _quantized_hls(hue, lightness, saturation)
        if minimum_contrast(candidate, spans) >= minimum_contrast_ratio:
            candidates.append((distance, lower, candidate))

    for point in points:
        consider(point, abs(point - original_lightness), point)
    for lower, upper in zip(points, points[1:]):
        middle = (lower + upper) / 2
        distance = max(lower - original_lightness, original_lightness - upper, 0.0)
        consider(middle, distance, lower)
    if not candidates:
        raise DigitColorAdaptationError('No quantized color on the fixed HLS path meets the contrast threshold')
    return min(candidates)[2]


def _weighted_choice(rng: Random, weights: dict[str, float]) -> str:
    return rng.choices(tuple(weights), weights=tuple(weights.values()), k=1)[0]


def _sample_interval(rng: Random, intervals: tuple[tuple[float, float], ...]) -> float:
    """Sample uniformly over the union, or select a singleton if all are points."""
    widths = [upper - lower for lower, upper in intervals]
    total = sum(widths)
    if total == 0:
        return rng.choice(intervals)[0]
    offset = rng.random() * total
    for (lower, upper), width in zip(intervals, widths):
        if width and offset < width:
            return lower + offset
        offset -= width
    return next(upper for (lower, upper), width in zip(reversed(intervals), reversed(widths)) if width)


def _lightness_at_luminance(hue: float, saturation: float, target: float) -> float:
    if target == 0.0 or target == 1.0:
        return target
    lower, upper = 0.0, 1.0
    for _ in range(48):
        middle = (lower + upper) / 2
        if _encoded_luminance(hls_to_rgb(hue, middle, saturation)) < target:
            lower = middle
        else:
            upper = middle
    return (lower + upper) / 2


def _feasible_lightness_regions(
    hue: float, saturation: float, feasible: tuple[tuple[float, float], ...],
) -> tuple[tuple[float, float], ...]:
    return tuple((_lightness_at_luminance(hue, saturation, lower),
                  _lightness_at_luminance(hue, saturation, upper)) for lower, upper in feasible)


def sample_conventional_digit_palette(revealed_color: str, rng: Random) -> tuple[str, ...]:
    """Perturb one conventional palette together, then limit its colors."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    palettes = LIGHT_CONVENTIONAL_DIGIT_PALETTES if group == 'light' else DARK_CONVENTIONAL_DIGIT_PALETTES
    colors = perturb_palette(rng.choice(palettes), rng)
    return tuple(limit_foreground_luminance(color, group) for color in colors)


def sample_monochrome_digit_palette(revealed_color: str, rng: Random) -> tuple[str, ...]:
    """Choose and finalize one color for all eight digits."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    color = perturb_color(rng.choice(inventory), rng)
    return (limit_foreground_luminance(color, group),) * 8


def sample_multicolor_digit_palette(revealed_color: str, rng: Random) -> tuple[str, ...]:
    """Select eight distinct sources and independently finalize each color."""
    inventory = foreground_colors(revealed_color)
    group = 'light' if inventory is LIGHT_COLORS else 'dark'
    colors = rng.sample(inventory, 8)
    return tuple(limit_foreground_luminance(perturb_color(color, rng), group) for color in colors)


def sample_digit_palette(revealed_color: str, rng: Random) -> tuple[str, ...]:
    """Choose one palette mode for the resolved primary revealed surface."""
    mode = _weighted_choice(rng, DIGIT_COLOR_MODE_WEIGHTS)
    if mode == 'conventional':
        return sample_conventional_digit_palette(revealed_color, rng)
    if mode == 'monochrome':
        return sample_monochrome_digit_palette(revealed_color, rng)
    return sample_multicolor_digit_palette(revealed_color, rng)
