"""Explicit conventional digit palettes adapted to revealed surface contrast."""

from colorsys import hls_to_rgb, rgb_to_hls
from collections.abc import Iterable
from random import Random

from .contrast import DIGIT_MIN_CONTRAST, feasible_luminance_ranges, minimum_contrast
from .color_sampling import _encoded_luminance, relative_luminance
from .digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS


DIGIT_COLOR_MODE_WEIGHTS = {"conventional": 0.40, "monochrome": 0.30, "multicolor": 0.30}
DIGIT_SATURATION_WEIGHTS = {"neutral": 0.20, "muted": 0.30, "colorful": 0.50}
DIGIT_SATURATION_RANGES = {
    "neutral": (0.00, 0.12), "muted": (0.12, 0.45), "colorful": (0.45, 1.00),
}
DIGIT_MULTICOLOR_LUMINANCE_MODE_WEIGHTS = {"shared": 0.30, "independent": 0.70}
DIGIT_MULTICOLOR_COUNT_RANGE = (2, 8)
# Bound retries for quantization at a boundary and for duplicate source colors.
DIGIT_LIGHTNESS_ATTEMPTS = 24
DIGIT_COLOR_ATTEMPTS = 64
# Larger luminance differences indicate a fallback, not quantization error.
DIGIT_SHARED_MAX_LUMINANCE_ERROR = 0.01

CONVENTIONAL_DIGIT_PALETTES = (DIGIT_COLORS, MICROSOFT_COLORS, GOOGLE_COLORS)


class DigitColorAdaptationError(ValueError):
    """The specified surfaces cannot support the requested digit colors."""


class DigitColorSamplingError(DigitColorAdaptationError):
    """A generated digit palette could not satisfy the requested constraints."""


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


def _generated_color(
    rng: Random, spans: tuple[tuple[float, float], ...], feasible: tuple[tuple[float, float], ...],
    category: str, target: float | None,
) -> str:
    hue = rng.random()
    saturation = rng.uniform(*DIGIT_SATURATION_RANGES[category])
    if target is None:
        regions = _feasible_lightness_regions(hue, saturation, feasible)
        for _ in range(DIGIT_LIGHTNESS_ATTEMPTS):
            candidate = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
            if minimum_contrast(candidate, spans) >= DIGIT_MIN_CONTRAST:
                return candidate
        raise DigitColorSamplingError('No valid quantized color sampled on this HLS path')

    # Test each representable RGB region so the choice is nearest to the target,
    # including at narrow ranges and quantization boundaries.
    points = _lightness_transitions(hue, saturation)
    samples = points + [(lower + upper) / 2 for lower, upper in zip(points, points[1:])]
    candidates = []
    for lightness in samples:
        color = _quantized_hls(hue, lightness, saturation)
        luminance = relative_luminance(color)
        if minimum_contrast(color, spans) >= DIGIT_MIN_CONTRAST:
            candidates.append((abs(luminance - target), luminance, color))
    if not candidates:
        raise DigitColorSamplingError('No valid quantized color on this HLS path')
    error, _, color = min(candidates)
    if error > DIGIT_SHARED_MAX_LUMINANCE_ERROR:
        raise DigitColorSamplingError('Quantized color is too far from the shared luminance')
    return color


def _sampling_inputs(background_spans, rng, saturation_category):
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected background intervals') from exc
    feasible = feasible_luminance_ranges(spans, DIGIT_MIN_CONTRAST)
    if not feasible:
        raise DigitColorSamplingError('No feasible foreground luminance range')
    category = (_weighted_choice(rng, DIGIT_SATURATION_WEIGHTS)
                if saturation_category is None else saturation_category)
    if category not in DIGIT_SATURATION_RANGES:
        raise ValueError(f'Unknown digit saturation category: {category}')
    return spans, feasible, category


def sample_monochrome_digit_palette(
    background_spans: Iterable[tuple[float, float]], rng: Random, *, saturation_category: str | None = None,
) -> tuple[str, ...]:
    """Sample one contrast-valid color and use it for all eight digits."""
    spans, feasible, category = _sampling_inputs(background_spans, rng, saturation_category)
    for _ in range(DIGIT_COLOR_ATTEMPTS):
        try:
            color = _generated_color(rng, spans, feasible, category, None)
            return (color,) * 8
        except DigitColorSamplingError:
            continue
    raise DigitColorSamplingError('Could not sample a valid monochrome digit color')


def sample_multicolor_digit_palette(
    background_spans: Iterable[tuple[float, float]], rng: Random, *,
    saturation_category: str | None = None, luminance_mode: str | None = None, count: int | None = None,
) -> tuple[str, ...]:
    """Generate a distinct color pool and assign it across eight digits."""
    spans, feasible, category = _sampling_inputs(background_spans, rng, saturation_category)
    mode = (_weighted_choice(rng, DIGIT_MULTICOLOR_LUMINANCE_MODE_WEIGHTS)
            if luminance_mode is None else luminance_mode)
    if mode not in DIGIT_MULTICOLOR_LUMINANCE_MODE_WEIGHTS:
        raise ValueError(f'Unknown digit luminance mode: {mode}')
    if count is None:
        count = rng.randint(*DIGIT_MULTICOLOR_COUNT_RANGE)
    if type(count) is not int or not DIGIT_MULTICOLOR_COUNT_RANGE[0] <= count <= DIGIT_MULTICOLOR_COUNT_RANGE[1]:
        raise ValueError('Distinct digit color count must be an integer between 2 and 8')
    target = _sample_interval(rng, feasible) if mode == 'shared' else None
    colors = []
    for _ in range(DIGIT_COLOR_ATTEMPTS * count):
        try:
            color = _generated_color(rng, spans, feasible, category, target)
        except DigitColorSamplingError:
            continue
        if color not in colors:
            colors.append(color)
            if len(colors) == count:
                break
    if len(colors) != count:
        raise DigitColorSamplingError(f'Could not sample {count} distinct digit colors in {mode} mode')
    result = colors + [rng.choice(colors) for _ in range(8 - count)]
    rng.shuffle(result)
    return tuple(result)


def sample_digit_palette(background_spans: Iterable[tuple[float, float]], rng: Random) -> tuple[str, ...]:
    """Sample one of the three independent digit palette modes."""
    mode = _weighted_choice(rng, DIGIT_COLOR_MODE_WEIGHTS)
    if mode == 'conventional':
        return sample_conventional_digit_palette(background_spans, rng)
    if mode == 'monochrome':
        return sample_monochrome_digit_palette(background_spans, rng)
    return sample_multicolor_digit_palette(background_spans, rng)
