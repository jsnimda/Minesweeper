"""Contrast-aware question mark color sampling for covered surfaces."""

from collections.abc import Iterable
from colorsys import rgb_to_hls
from random import Random

from .contrast import feasible_luminance_ranges, minimum_contrast
from .color_sampling import rgb_to_oklab
from .game_state_colors import EXPLODED_FILL, WRONG_FLAG_CROSS
from .mine_color_sampling import MINE_MIN_CONTRAST, mine_color_is_valid, structural_mine_spans
from .flag_color_sampling import _intersection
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


def _angular_hue(rng: Random, ranges: tuple[tuple[float, float], ...]) -> float:
    return (_sample_interval(rng, ranges) % 360.0) / 360.0


def _explosion_hue(rng: Random, mode: str) -> float:
    if mode == 'warm':
        return _angular_hue(rng, EXPLODED_WARM_HUE_RANGES)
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


WRONG_FLAG_COLOR_MODE_WEIGHTS = {'conventional': 0.50, 'warm': 0.30, 'unrestricted': 0.20}
WRONG_FLAG_WARM_HUE_RANGES = ((0.0, 60.0), (345.0, 360.0))
WRONG_FLAG_SATURATION_WEIGHTS = {'neutral': 0.10, 'muted': 0.30, 'colorful': 0.60}
WRONG_FLAG_SATURATION_RANGES = {'neutral': (0.00, 0.12), 'muted': (0.12, 0.45), 'colorful': (0.45, 1.00)}
WRONG_FLAG_SURFACE_MIN_CONTRAST = 1.65
WRONG_FLAG_MINE_MIN_CONTRAST = 1.65
CONVENTIONAL_WRONG_FLAG_COLORS = (WRONG_FLAG_CROSS,)


class WrongFlagColorSamplingError(DigitColorAdaptationError):
    """The finalized mine and revealed surface cannot support a cross color."""


def wrong_flag_feasible_ranges(
    revealed_spans, mine_body, *, design=None, style=None, variant='classic',
    surface_min_contrast=WRONG_FLAG_SURFACE_MIN_CONTRAST, mine_min_contrast=WRONG_FLAG_MINE_MIN_CONTRAST,
):
    """Intersect surface and complete mine-structure contrast regions."""
    try:
        spans = tuple(revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected revealed luminance intervals') from exc
    structure = structural_mine_spans(mine_body, design=design, style=style, variant=variant)
    surface_ranges = feasible_luminance_ranges(spans, surface_min_contrast)
    mine_ranges = feasible_luminance_ranges(structure, mine_min_contrast)
    return _intersection(surface_ranges, mine_ranges)


def wrong_flag_color_is_valid(color, revealed_spans, mine_body, *, design=None, style=None, variant='classic') -> bool:
    """Check surface and structural contrast; actual overlap is not modeled."""
    try:
        spans = tuple(revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected revealed luminance intervals') from exc
    structure = structural_mine_spans(mine_body, design=design, style=style, variant=variant)
    return (minimum_contrast(color, spans) >= WRONG_FLAG_SURFACE_MIN_CONTRAST
            and minimum_contrast(color, structure) >= WRONG_FLAG_MINE_MIN_CONTRAST)


def _wrong_flag_inputs(revealed_spans, mine_body, design, style, variant):
    try:
        spans = tuple(revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected revealed luminance intervals') from exc
    structure = structural_mine_spans(mine_body, design=design, style=style, variant=variant)
    surface_ranges = feasible_luminance_ranges(spans, WRONG_FLAG_SURFACE_MIN_CONTRAST)
    mine_ranges = feasible_luminance_ranges(structure, WRONG_FLAG_MINE_MIN_CONTRAST)
    if not surface_ranges:
        raise WrongFlagColorSamplingError('No surface-compatible cross luminance')
    if not mine_ranges:
        raise WrongFlagColorSamplingError('No mine-compatible cross luminance')
    feasible = _intersection(surface_ranges, mine_ranges)
    if not feasible:
        raise WrongFlagColorSamplingError('No intersection of surface and mine cross luminance ranges')
    return spans, structure, feasible


def _wrong_flag_valid(color, spans, structure):
    return (minimum_contrast(color, spans) >= WRONG_FLAG_SURFACE_MIN_CONTRAST
            and minimum_contrast(color, structure) >= WRONG_FLAG_MINE_MIN_CONTRAST)


def adapt_wrong_flag_color(color, revealed_spans, mine_body, *, design=None, style=None, variant='classic') -> str:
    """Adapt on the fixed-HLS path; equal lightness distances prefer darker."""
    spans, structure, _ = _wrong_flag_inputs(revealed_spans, mine_body, design, style, variant)
    if _wrong_flag_valid(color, spans, structure):
        return color
    channels = tuple(value / 255 for value in bytes.fromhex(color[1:]))
    hue, original, saturation = rgb_to_hls(*channels)
    points = _lightness_transitions(hue, saturation)
    candidates = []
    def consider(lightness, distance, lower):
        candidate = _quantized_hls(hue, lightness, saturation)
        if _wrong_flag_valid(candidate, spans, structure):
            candidates.append((distance, lower, candidate))
    for point in points:
        consider(point, abs(point - original), point)
    for lower, upper in zip(points, points[1:]):
        consider((lower + upper) / 2, max(lower - original, original - upper, 0.0), lower)
    if not candidates:
        raise WrongFlagColorSamplingError('No valid quantized cross color on the fixed HLS path')
    return min(candidates)[2]


def sample_conventional_wrong_flag_color(revealed_spans, mine_body, rng: Random, *,
                                         design=None, style=None, variant='classic') -> str:
    spans, _, _ = _wrong_flag_inputs(revealed_spans, mine_body, design, style, variant)
    return adapt_wrong_flag_color(rng.choice(CONVENTIONAL_WRONG_FLAG_COLORS), spans, mine_body,
                                  design=design, style=style, variant=variant)


def sample_generated_wrong_flag_color(revealed_spans, mine_body, rng: Random, *, mode,
                                      design=None, style=None, variant='classic', saturation_category=None,
                                      hue_degrees: float | None = None) -> str:
    if mode not in ('warm', 'unrestricted'):
        raise ValueError(f'Unknown generated wrong flag mode: {mode}')
    if hue_degrees is not None:
        if not isinstance(hue_degrees, (int, float)) or isinstance(hue_degrees, bool) or not 0 <= hue_degrees <= 360:
            raise ValueError('Wrong flag hue must be between 0 and 360 degrees')
        if mode == 'warm' and not (0 <= hue_degrees <= 60 or 345 <= hue_degrees <= 360):
            raise ValueError('Wrong flag hue is outside the warm ranges')
    spans, structure, feasible = _wrong_flag_inputs(revealed_spans, mine_body, design, style, variant)
    category = (_weighted_choice(rng, WRONG_FLAG_SATURATION_WEIGHTS)
                if saturation_category is None else saturation_category)
    if category not in WRONG_FLAG_SATURATION_RANGES:
        raise ValueError(f'Unknown wrong flag saturation category: {category}')
    for _ in range(DIGIT_COLOR_ATTEMPTS):
        if hue_degrees is not None:
            hue = (hue_degrees % 360) / 360
        else:
            hue = _angular_hue(rng, WRONG_FLAG_WARM_HUE_RANGES) if mode == 'warm' else rng.random()
        saturation = rng.uniform(*WRONG_FLAG_SATURATION_RANGES[category])
        regions = _feasible_lightness_regions(hue, saturation, feasible)
        for _ in range(DIGIT_LIGHTNESS_ATTEMPTS):
            candidate = _quantized_hls(hue, _sample_interval(rng, regions), saturation)
            if _wrong_flag_valid(candidate, spans, structure):
                return candidate
    raise WrongFlagColorSamplingError('Could not sample a valid wrong flag cross color')


def sample_wrong_flag_color(revealed_spans, mine_body, rng: Random, *, design=None, style=None,
                            variant='classic', mode=None, saturation_category=None) -> str:
    if mode is None:
        mode = _weighted_choice(rng, WRONG_FLAG_COLOR_MODE_WEIGHTS)
    if mode == 'conventional':
        return sample_conventional_wrong_flag_color(revealed_spans, mine_body, rng,
                                                     design=design, style=style, variant=variant)
    return sample_generated_wrong_flag_color(revealed_spans, mine_body, rng, mode=mode,
                                               design=design, style=style, variant=variant,
                                               saturation_category=saturation_category)


FLAG_OVER_MINE_SURFACE_MIN_CONTRAST = 1.65
FLAG_OVER_MINE_MIN_CONTRAST = 1.65


def flag_over_mine_constraints(style, revealed_spans, mine_body, *, mine_design=None,
                               variant='classic', enabled=False):
    """Build optional Windows 7 compound constraints after the mine is chosen.

    Enabling the condition is the caller's decision. Non-Windows styles never
    receive compound groups. Fixed legacy flag backing and geometric occlusion
    are not modeled by these color constraints.
    """
    from .mine_color_sampling import MINE_STYLES

    if style not in MINE_STYLES:
        raise ValueError(f'Unknown style: {style}')
    if type(enabled) is not bool:
        raise ValueError('enabled must be a boolean')
    if not enabled or style != 'windows7':
        return ()
    try:
        surface = tuple(tuple(interval) for interval in revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected revealed luminance intervals') from exc
    feasible_luminance_ranges(surface, FLAG_OVER_MINE_SURFACE_MIN_CONTRAST)
    mine = structural_mine_spans(mine_body, design=mine_design, style=style, variant=variant)
    return ((surface, FLAG_OVER_MINE_SURFACE_MIN_CONTRAST), (mine, FLAG_OVER_MINE_MIN_CONTRAST))


def flag_over_mine_colors_are_valid(style, flagged_spans, revealed_spans, mine_body, flag_colors, *,
                                    flag_design=None, mine_design=None, variant='classic', enabled=False):
    """Check ordinary flag/mine and enabled compound requirements.

    Flag fill is unused for outline designs. Equal fill and ink are treated as
    intentional monochrome. The legacy fixed backing and symbol occlusion are
    outside this analytical color policy.
    """
    from .color_sampling import contrast_ratio
    from .flag_color_sampling import FLAG_DESIGNS, FLAG_INTERNAL_MIN_CONTRAST, _satisfies

    if flag_design not in FLAG_DESIGNS:
        raise ValueError(f'Unknown flag design: {flag_design}')
    try:
        flagged = tuple(flagged_spans)
        revealed = tuple(revealed_spans)
    except TypeError as exc:
        raise ValueError('Expected flag and revealed luminance intervals') from exc
    constraints = flag_over_mine_constraints(style, revealed, mine_body, mine_design=mine_design,
                                               variant=variant, enabled=enabled)
    # Validate both sets even if an earlier color check fails.
    feasible_luminance_ranges(flagged, 1.0)
    feasible_luminance_ranges(revealed, 1.0)
    if not isinstance(flag_colors, dict) or 'flag_ink' not in flag_colors:
        raise ValueError('Flag colors must contain flag_ink')
    if flag_design != 'outline' and 'flag_fill' not in flag_colors:
        raise ValueError('Filled flags must contain flag_fill')
    consumed = [flag_colors['flag_ink']]
    if flag_design != 'outline':
        consumed.append(flag_colors['flag_fill'])
    if not all(_satisfies(color, flagged, constraints) for color in consumed):
        return False
    if len(consumed) == 2 and consumed[0].lower() != consumed[1].lower():
        if contrast_ratio(consumed[0], consumed[1]) < FLAG_INTERNAL_MIN_CONTRAST:
            return False
    return mine_color_is_valid(mine_body, revealed, design=mine_design, style=style, variant=variant)
