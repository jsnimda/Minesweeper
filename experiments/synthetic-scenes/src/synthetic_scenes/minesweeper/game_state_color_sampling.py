"""Contrast-aware question mark color sampling for covered surfaces."""

from collections.abc import Iterable
from colorsys import rgb_to_hls
from random import Random

from .contrast import feasible_luminance_ranges, minimum_contrast
from .color_sampling import rgb_to_oklab
from .game_state_colors import EXPLODED_FILL
from .mine_color_sampling import MINE_MIN_CONTRAST, mine_color_is_valid, structural_mine_spans
from .digit_color_sampling import (
    DIGIT_COLOR_ATTEMPTS, DIGIT_LIGHTNESS_ATTEMPTS, DigitColorAdaptationError,
    _feasible_lightness_regions, _lightness_transitions, _quantized_hls, _sample_interval, adapt_digit_color,
)
from .digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS


QUESTION_MARK_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'generated': 0.50}
QUESTION_MARK_SATURATION_WEIGHTS = {'neutral': 0.20, 'muted': 0.30, 'colorful': 0.50}
QUESTION_MARK_SATURATION_RANGES = {'neutral': (0.00, 0.12), 'muted': (0.12, 0.45), 'colorful': (0.45, 1.00)}
QUESTION_MARK_MIN_CONTRAST = 3.0

# The renderer falls back to digit 7 of the selected built-in digit palette.
CONVENTIONAL_QUESTION_MARK_COLORS = tuple(dict.fromkeys((DIGIT_COLORS[6], MICROSOFT_COLORS[6], GOOGLE_COLORS[6])))


class QuestionMarkColorSamplingError(DigitColorAdaptationError):
    """A question mark cannot satisfy the requested surface contrast."""


def _inputs(background_spans):
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('Expected background intervals') from exc
    feasible = feasible_luminance_ranges(spans, QUESTION_MARK_MIN_CONTRAST)
    if not feasible:
        raise QuestionMarkColorSamplingError('No feasible foreground luminance range')
    return spans, feasible


def _weighted_choice(rng: Random, weights: dict[str, float]) -> str:
    return rng.choices(tuple(weights), weights=tuple(weights.values()), k=1)[0]


def adapt_question_mark_color(color: str, background_spans: Iterable[tuple[float, float]]) -> str:
    """Adapt one color along its fixed HLS path using digit adaptation rules."""
    spans, _ = _inputs(background_spans)
    try:
        return adapt_digit_color(color, spans, QUESTION_MARK_MIN_CONTRAST)
    except DigitColorAdaptationError as exc:
        raise QuestionMarkColorSamplingError(str(exc)) from exc


def sample_conventional_question_mark_color(background_spans: Iterable[tuple[float, float]], rng: Random) -> str:
    """Choose one built-in digit-seven fallback uniformly, independent of style."""
    spans, _ = _inputs(background_spans)
    return adapt_question_mark_color(rng.choice(CONVENTIONAL_QUESTION_MARK_COLORS), spans)


def sample_generated_question_mark_color(
    background_spans: Iterable[tuple[float, float]], rng: Random, *, saturation_category: str | None = None,
) -> str:
    """Sample a contrast-valid quantized color from feasible HLS regions."""
    spans, feasible = _inputs(background_spans)
    category = (_weighted_choice(rng, QUESTION_MARK_SATURATION_WEIGHTS)
                if saturation_category is None else saturation_category)
    if category not in QUESTION_MARK_SATURATION_RANGES:
        raise ValueError(f'Unknown question mark saturation category: {category}')
    for _ in range(DIGIT_COLOR_ATTEMPTS):
        saturation = rng.uniform(*QUESTION_MARK_SATURATION_RANGES[category])
        hue = rng.random()
        regions = _feasible_lightness_regions(hue, saturation, feasible)
        for _ in range(DIGIT_LIGHTNESS_ATTEMPTS):
            color = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
            if minimum_contrast(color, spans) >= QUESTION_MARK_MIN_CONTRAST:
                return color
    raise QuestionMarkColorSamplingError('Could not sample a valid quantized question mark color')


def sample_question_mark_color(
    background_spans: Iterable[tuple[float, float]], rng: Random, *, mode: str | None = None,
    saturation_category: str | None = None,
) -> str:
    """Sample an explicit independent question mark color."""
    if mode is None:
        mode = _weighted_choice(rng, QUESTION_MARK_COLOR_MODE_WEIGHTS)
    if mode == 'conventional':
        return sample_conventional_question_mark_color(background_spans, rng)
    if mode == 'generated':
        return sample_generated_question_mark_color(background_spans, rng, saturation_category=saturation_category)
    raise ValueError(f'Unknown question mark color mode: {mode}')


EXPLODED_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'warm': 0.30, 'unrestricted': 0.20}
EXPLODED_WARM_HUE_RANGES = ((0.0, 60.0), (345.0, 360.0))
EXPLODED_SATURATION_WEIGHTS = {'neutral': 0.10, 'muted': 0.30, 'colorful': 0.60}
EXPLODED_SATURATION_RANGES = {'neutral': (0.00, 0.12), 'muted': (0.12, 0.45), 'colorful': (0.45, 1.00)}
EXPLODED_MIN_COLOR_DISTANCE = 0.10
CONVENTIONAL_EXPLODED_COLORS = (EXPLODED_FILL,)


class ExplodedColorSamplingError(DigitColorAdaptationError):
    """A finalized mine and revealed surface cannot support an explosion color."""


def _explosion_inputs(revealed_colors, revealed_spans, mine_body, design, style, variant):
    try:
        colors = tuple(revealed_colors)
        spans = tuple(revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected revealed colors and luminance intervals') from exc
    if not colors:
        raise ValueError('Revealed surface colors must not be empty')
    labs = tuple(rgb_to_oklab(color) for color in colors)
    structure = structural_mine_spans(mine_body, design=design, style=style, variant=variant)
    feasible = feasible_luminance_ranges(structure, MINE_MIN_CONTRAST)
    if not feasible:
        raise ExplodedColorSamplingError('No feasible explosion luminance range for the mine')
    if not mine_color_is_valid(mine_body, spans, design=design, style=style, variant=variant):
        raise ExplodedColorSamplingError('Mine structure does not contrast with the ordinary revealed surface')
    return labs, structure, feasible


def _minimum_oklab_distance(color: str, labs: tuple[tuple[float, float, float], ...]) -> float:
    candidate = rgb_to_oklab(color)
    return min(sum((a - b) ** 2 for a, b in zip(candidate, other)) ** 0.5 for other in labs)


def _explosion_valid(color, labs, structure):
    return (minimum_contrast(color, structure) >= MINE_MIN_CONTRAST
            and _minimum_oklab_distance(color, labs) >= EXPLODED_MIN_COLOR_DISTANCE)


def exploded_color_is_valid(color, revealed_colors, mine_body, *, revealed_spans, design=None, style=None,
                            variant='classic') -> bool:
    """Check mine contrast on both surfaces and perceptual separation.

    Representative colors do not guarantee separation from every rendered pixel.
    Ordinary mine contrast is required because transformed mines can overhang the
    inset explosion overlay and draw on the revealed surface.
    """
    labs, structure, _ = _explosion_inputs(revealed_colors, revealed_spans, mine_body, design, style, variant)
    return _explosion_valid(color, labs, structure)


def adapt_exploded_color(color, revealed_colors, mine_body, *, revealed_spans, design=None, style=None,
                         variant='classic') -> str:
    """Find the nearest valid fixed-HLS quantized region; ties favor darker."""
    labs, structure, _ = _explosion_inputs(revealed_colors, revealed_spans, mine_body, design, style, variant)
    if _explosion_valid(color, labs, structure):
        return color
    channels = tuple(value / 255 for value in bytes.fromhex(color[1:]))
    hue, original, saturation = rgb_to_hls(*channels)
    points = _lightness_transitions(hue, saturation)
    candidates = []
    def consider(lightness, distance, lower):
        candidate = _quantized_hls(hue, lightness, saturation)
        if _explosion_valid(candidate, labs, structure):
            candidates.append((distance, lower, candidate))
    for point in points:
        consider(point, abs(point - original), point)
    for lower, upper in zip(points, points[1:]):
        consider((lower + upper) / 2, max(lower - original, original - upper, 0.0), lower)
    if not candidates:
        raise ExplodedColorSamplingError('No valid quantized explosion color on the fixed HLS path')
    return min(candidates)[2]


def sample_conventional_exploded_color(revealed_colors, mine_body, rng: Random, *, revealed_spans,
                                       design=None, style=None, variant='classic') -> str:
    colors = tuple(revealed_colors)
    spans = tuple(revealed_spans)
    _explosion_inputs(colors, spans, mine_body, design, style, variant)
    return adapt_exploded_color(rng.choice(CONVENTIONAL_EXPLODED_COLORS), colors, mine_body,
                                revealed_spans=spans, design=design, style=style, variant=variant)


def _explosion_hue(rng: Random, mode: str) -> float:
    if mode == 'warm':
        return (_sample_interval(rng, EXPLODED_WARM_HUE_RANGES) % 360.0) / 360.0
    return rng.random()


def sample_generated_exploded_color(revealed_colors, mine_body, rng: Random, *, revealed_spans, mode,
                                    design=None, style=None, variant='classic', saturation_category=None,
                                    hue_degrees: float | None = None) -> str:
    if mode not in ('warm', 'unrestricted'):
        raise ValueError(f'Unknown generated explosion mode: {mode}')
    if hue_degrees is not None:
        if not isinstance(hue_degrees, (int, float)) or isinstance(hue_degrees, bool) or not 0 <= hue_degrees <= 360:
            raise ValueError('Explosion hue must be between 0 and 360 degrees')
        if mode == 'warm' and not (0 <= hue_degrees <= 60 or 345 <= hue_degrees <= 360):
            raise ValueError('Explosion hue is outside the warm ranges')
    labs, structure, feasible = _explosion_inputs(revealed_colors, revealed_spans, mine_body, design, style, variant)
    category = (_weighted_choice(rng, EXPLODED_SATURATION_WEIGHTS)
                if saturation_category is None else saturation_category)
    if category not in EXPLODED_SATURATION_RANGES:
        raise ValueError(f'Unknown explosion saturation category: {category}')
    for _ in range(DIGIT_COLOR_ATTEMPTS):
        hue = _explosion_hue(rng, mode) if hue_degrees is None else (hue_degrees % 360) / 360
        saturation = rng.uniform(*EXPLODED_SATURATION_RANGES[category])
        regions = _feasible_lightness_regions(hue, saturation, feasible)
        for _ in range(DIGIT_LIGHTNESS_ATTEMPTS):
            candidate = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
            if _explosion_valid(candidate, labs, structure):
                return candidate
    raise ExplodedColorSamplingError('Could not sample a valid explosion color')


def sample_exploded_color(revealed_colors, mine_body, rng: Random, *, revealed_spans, design=None, style=None,
                          variant='classic', mode=None, saturation_category=None) -> str:
    if mode is None:
        mode = _weighted_choice(rng, EXPLODED_COLOR_MODE_WEIGHTS)
    if mode == 'conventional':
        return sample_conventional_exploded_color(revealed_colors, mine_body, rng, revealed_spans=revealed_spans,
                                                  design=design, style=style, variant=variant)
    return sample_generated_exploded_color(revealed_colors, mine_body, rng, revealed_spans=revealed_spans,
                                            mode=mode, design=design, style=style, variant=variant,
                                            saturation_category=saturation_category)
