"""Analytical foreground contrast against revealed board surfaces.

Spans approximate symbol-bearing face colors, not decorative borders or glyph
coverage. Gradient bounds enclose encoded RGB channels independently; this is
conservative for arbitrary endpoint hues but can be wider than rendered colors.
"""

import math
from collections.abc import Iterable
from numbers import Real

from .color_sampling import contrast_ratio, relative_luminance
from .palette import BoardPalette


DIGIT_MIN_CONTRAST = 3.0
LuminanceSpans = tuple[tuple[float, float], ...]


def _number(value: float, name: str, low: float, high: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f'{name} must be finite and between {low} and {high}')
    return float(value)


def _validate_spans(background_spans: Iterable[tuple[float, float]]) -> LuminanceSpans:
    try:
        spans = tuple(background_spans)
    except TypeError as exc:
        raise ValueError('background spans must be a nonempty collection of intervals') from exc
    if not spans:
        raise ValueError('background spans must not be empty')
    result = []
    for span in spans:
        if not isinstance(span, (tuple, list)) or len(span) != 2:
            raise ValueError('each background span must contain two endpoints')
        lower = _number(span[0], 'span lower endpoint', 0.0, 1.0)
        upper = _number(span[1], 'span upper endpoint', 0.0, 1.0)
        if lower > upper:
            raise ValueError('span lower endpoint must not exceed upper endpoint')
        result.append((lower, upper))
    return tuple(result)


def _luminance_contrast(first: float, second: float) -> float:
    return (max(first, second) + 0.05) / (min(first, second) + 0.05)


def minimum_contrast(color: str, background_spans: Iterable[tuple[float, float]]) -> float:
    """Minimum contrast against every luminance in the closed intervals."""
    spans = _validate_spans(background_spans)
    luminance = relative_luminance(color)
    return min(_luminance_contrast(luminance, min(max(luminance, lower), upper))
               for lower, upper in spans)


def feasible_luminance_ranges(
    background_spans: Iterable[tuple[float, float]], minimum_contrast: float,
) -> LuminanceSpans:
    """Intersect all foreground luminances meeting the requested contrast."""
    spans = _validate_spans(background_spans)
    ratio = _number(minimum_contrast, 'minimum contrast', 1.0, 21.0)
    if ratio == 1.0:
        return ((0.0, 1.0),)
    feasible = [(0.0, 1.0)]
    for lower, upper in spans:
        dark_max = (lower + 0.05) / ratio - 0.05
        bright_min = ratio * (upper + 0.05) - 0.05
        choices = []
        if dark_max >= 0.0:
            choices.append((0.0, min(1.0, dark_max)))
        if bright_min <= 1.0:
            choices.append((max(0.0, bright_min), 1.0))
        intersections = []
        for left, right in feasible:
            for start, end in choices:
                lo, hi = max(left, start), min(right, end)
                if lo <= hi:
                    intersections.append((lo, hi))
        feasible = intersections
        if not feasible:
            return ()
    merged = []
    for lower, upper in sorted(feasible):
        if merged and lower <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return tuple(merged)


def _rgb_box(colors: Iterable[str]) -> tuple[str, str]:
    """Enclose all componentwise encoded-RGB interpolations of the colors."""
    channels = [bytes.fromhex(color.lstrip('#')) for color in colors]
    lower = bytes(min(values) for values in zip(*channels))
    upper = bytes(max(values) for values in zip(*channels))
    return '#' + lower.hex(), '#' + upper.hex()


def _gradient_span(*colors: str) -> tuple[float, float]:
    lower, upper = _rgb_box(colors)
    return relative_luminance(lower), relative_luminance(upper)


def revealed_surface_spans(
    style: str, palette: BoardPalette | dict | None = None, *, theme: str = 'default',
) -> LuminanceSpans:
    """Analyze the resolved revealed face for a style and optional override.

    The windows7 interval covers its full endpoint interpolation and face
    gradient, not decorative inner frames or covered-neighbor shadows. Gradient
    channel bounds may include combinations absent from the actual gradient.
    """
    # Import production style definitions lazily; their renderers depend on Skia.
    from .renderer import STYLES
    from .styles import microsoft, windows7

    if style not in STYLES:
        raise ValueError(f'Unknown style: {style}')
    module = STYLES[style]
    if theme not in module.THEMES:
        raise ValueError(f'Unknown theme: {theme}')
    override = None if palette is None else BoardPalette.model_validate(palette)
    if override is not None:
        override.validate_style(style)
        surfaces = module.resolve_palette(override)
    else:
        surfaces = None

    if style == 'classic':
        face = module.THEMES[theme][0] if surfaces is None else surfaces['revealed_face']
        value = relative_luminance(face)
        return ((value, value),)
    if style in ('flat', 'rounded'):
        face = module.THEMES[theme][1] if surfaces is None else surfaces['revealed']
        value = relative_luminance(face)
        return ((value, value),)
    if style == 'google':
        colors = module.THEMES[theme][1] if surfaces is None else surfaces['revealed']
        values = sorted(set(relative_luminance(color) for color in colors))
        return tuple((value, value) for value in values)
    if style == 'microsoft':
        colors = microsoft.REVEALED_DEFAULT if surfaces is None else (
            surfaces['revealed_center'], surfaces['revealed_rim'],
        )
        return (_gradient_span(*colors),)

    resolved = module.THEMES[theme] if surfaces is None else surfaces
    low_tone, high_tone = _rgb_box((resolved['opened_dark'], resolved['opened_light']))
    highlight = 1.0 if override is None else windows7.highlight_multiplier(override.revealed)
    bright_stop, _ = windows7.revealed_gradient_colors(high_tone, highlight)
    return (_gradient_span(low_tone, bright_stop),)


def covered_surface_spans(
    style: str, palette: BoardPalette | dict | None = None, *, theme: str = 'default',
) -> LuminanceSpans:
    """Analyze covered symbol-bearing faces, excluding frames and boundaries.

    Windows 7 bounds include its covered glass gradient and translucent white
    reflection and specular line. RGB envelopes are conservative for arbitrary endpoints;
    they do not model glyph coverage or decorative surface components.
    """
    from .renderer import STYLES
    from .styles import windows7

    if style not in STYLES:
        raise ValueError(f'Unknown style: {style}')
    module = STYLES[style]
    if theme not in module.THEMES:
        raise ValueError(f'Unknown theme: {theme}')
    override = None if palette is None else BoardPalette.model_validate(palette)
    if override is not None:
        override.validate_style(style)
        surfaces = module.resolve_palette(override)
    else:
        surfaces = None
    if style == 'classic':
        face = module.THEMES[theme][0] if surfaces is None else surfaces['covered_face']
        value = relative_luminance(face)
        return ((value, value),)
    if style in ('flat', 'rounded'):
        face = module.THEMES[theme][0] if surfaces is None else surfaces['covered']
        value = relative_luminance(face)
        return ((value, value),)
    if style == 'google':
        colors = module.THEMES[theme][0] if surfaces is None else surfaces['covered']
        values = sorted(set(relative_luminance(color) for color in colors))
        return tuple((value, value) for value in values)
    if style == 'microsoft':
        colors = module.THEMES[theme] if surfaces is None else (surfaces['covered_center'], surfaces['covered_rim'])
        return (_gradient_span(*colors),)
    resolved = module.THEMES[theme] if surfaces is None else surfaces
    low_tone, high_tone = _rgb_box((resolved['dark'], resolved['light']))
    highlight = 1.0 if override is None else windows7.highlight_multiplier(override.covered)
    shadow = resolved.get('glass_shadow', '#141c37')
    low_stops = windows7.covered_glass_colors(low_tone, shadow, highlight)
    high_stops = windows7.covered_glass_colors(high_tone, shadow, highlight)
    specular = windows7.covered_specular_color(high_tone, highlight)
    low_color, high_color = _rgb_box((*low_stops, *high_stops, specular))
    alpha = windows7.covered_reflection_alpha(highlight)
    # Ceiling bounds the 8-bit white-over-color blend regardless of rounding.
    channels = bytes.fromhex(high_color[1:])
    reflected = bytes((channel * (255 - alpha) + 255 * alpha + 254) // 255 for channel in channels)
    return (_gradient_span(low_color, '#' + reflected.hex()),)


def flagged_surface_spans(
    style: str, palette: BoardPalette | dict | None = None, *, theme: str = 'default',
) -> LuminanceSpans:
    """Analyze ordinary flagged faces; lost-game mine overlays are excluded."""
    if style != 'microsoft':
        return covered_surface_spans(style, palette, theme=theme)
    from .styles import microsoft

    if theme not in microsoft.THEMES:
        raise ValueError(f'Unknown theme: {theme}')
    if palette is None:
        # Built-in Microsoft flagged tile uses these production _tile arguments.
        from .styles.microsoft import FLAG_DEFAULT
        colors = FLAG_DEFAULT[:2]
    else:
        override = BoardPalette.model_validate(palette)
        override.validate_style(style)
        surfaces = microsoft.resolve_palette(override)
        colors = (surfaces['flag_center'], surfaces['flag_rim'])
    return (_gradient_span(*colors),)


def revealed_surface_colors(
    style: str, palette: BoardPalette | dict | None = None, *, theme: str = 'default',
) -> tuple[str, ...]:
    """Representative quantized revealed face colors, not a pixel guarantee.

    Samples nine positions along each production gradient segment. Windows 7
    combines nine lighting tones with nine positions on each face gradient;
    its revealed face has no translucent reflection overlay.
    """
    from .color_sampling import mix_rgb
    from .renderer import STYLES
    from .styles import microsoft, windows7

    if style not in STYLES:
        raise ValueError(f'Unknown style: {style}')
    module = STYLES[style]
    if theme not in module.THEMES:
        raise ValueError(f'Unknown theme: {theme}')
    override = None if palette is None else BoardPalette.model_validate(palette)
    if override is not None:
        override.validate_style(style)
        surfaces = module.resolve_palette(override)
    else:
        surfaces = None
    if style == 'classic':
        return ((module.THEMES[theme][0] if surfaces is None else surfaces['revealed_face']).lower(),)
    if style in ('flat', 'rounded'):
        return ((module.THEMES[theme][1] if surfaces is None else surfaces['revealed']).lower(),)
    if style == 'google':
        colors = module.THEMES[theme][1] if surfaces is None else surfaces['revealed']
        return tuple(dict.fromkeys(color.lower() for color in colors))
    if style == 'microsoft':
        center, rim = microsoft.REVEALED_DEFAULT if surfaces is None else (
            surfaces['revealed_center'], surfaces['revealed_rim'],
        )
        return tuple(dict.fromkeys(mix_rgb(center, rim, step / 8) for step in range(9)))
    resolved = module.THEMES[theme] if surfaces is None else surfaces
    highlight = 1.0 if override is None else windows7.highlight_multiplier(override.revealed)
    colors = []
    for light_step in range(9):
        tone = mix_rgb(resolved['opened_dark'], resolved['opened_light'], light_step / 8)
        bright, base = windows7.revealed_gradient_colors(tone, highlight)
        colors.extend(mix_rgb(bright, base, step / 8) for step in range(9))
    return tuple(dict.fromkeys(colors))
