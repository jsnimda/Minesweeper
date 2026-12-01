"""Explicit conventional digit palettes adapted to revealed surface contrast."""

from colorsys import hls_to_rgb, rgb_to_hls
from collections.abc import Iterable
from random import Random

from .contrast import DIGIT_MIN_CONTRAST, feasible_luminance_ranges, minimum_contrast
from .digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS


CONVENTIONAL_DIGIT_PALETTES = (DIGIT_COLORS, MICROSOFT_COLORS, GOOGLE_COLORS)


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


def adapt_digit_palette(
    colors: Iterable[str], background_spans: Iterable[tuple[float, float]],
    minimum_contrast_ratio: float = DIGIT_MIN_CONTRAST,
) -> tuple[str, ...]:
    """Adapt all eight ordered digit colors, failing atomically on incompatibility."""
    if isinstance(colors, (str, bytes)):
        raise ValueError('Digit palette must contain exactly eight colors')
    try:
        palette = tuple(colors)
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected digit colors and background intervals') from exc
    if len(palette) != 8:
        raise ValueError('Digit palette must contain exactly eight colors')
    return tuple(adapt_digit_color(color, spans, minimum_contrast_ratio) for color in palette)


def sample_conventional_digit_palette(
    background_spans: Iterable[tuple[float, float]], rng: Random,
) -> tuple[str, ...]:
    """Uniformly choose one distinct production palette and adapt its colors."""
    return adapt_digit_palette(rng.choice(CONVENTIONAL_DIGIT_PALETTES), background_spans)
