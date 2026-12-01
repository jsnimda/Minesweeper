"""Contrast-aware question mark color sampling for covered surfaces."""

from collections.abc import Iterable
from random import Random

from .contrast import feasible_luminance_ranges, minimum_contrast
from .digit_color_sampling import (
    DIGIT_COLOR_ATTEMPTS, DIGIT_LIGHTNESS_ATTEMPTS, DigitColorAdaptationError,
    _feasible_lightness_regions, _quantized_hls, _sample_interval, adapt_digit_color,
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
