"""Shared primary surface colors, independent of style and dataset policy."""

from colorsys import hls_to_rgb
from random import Random
import re

from .palette import BoardPalette
from .microsoft_color import COVERED_RIM_MIX, REVEALED_RIM_MIX, FLAG_TINT_COLOR
from .windows7_color import (
    COVERED_DARK_MIX, COVERED_LIGHT_MIX, REVEALED_DARK_MIX, REVEALED_LIGHT_MIX,
)


COLOR_MODE_WEIGHTS = {"default": 0.20, "predefined": 0.40, "generated": 0.40}
COLOR_THEME_WEIGHTS = {"light": 0.80, "dark": 0.20}
SURFACE_SATURATION_WEIGHTS = {"neutral": 0.30, "muted": 0.45, "colorful": 0.25}
SURFACE_SATURATION_RANGES = {
    "neutral": (0.0, 0.12),
    "muted": (0.12, 0.45),
    "colorful": (0.45, 0.80),
}
SURFACE_HUE_OFFSET_RANGE = (-30.0, 30.0)
LIGHT_COVERED_LUMINANCE_RANGE = (0.12, 0.55)
LIGHT_REVEALED_LUMINANCE_RANGE = (0.40, 0.90)
LIGHT_MIN_LUMINANCE_GAP = 0.08
DARK_COVERED_LUMINANCE_RANGE = (0.12, 0.32)
DARK_REVEALED_LUMINANCE_RANGE = (0.025, 0.12)
DARK_MIN_LUMINANCE_GAP = 0.05

CLASSIC_HIGHLIGHT_MIX_RANGE = (0.15, 0.70)
CLASSIC_SHADOW_MIX_RANGE = (0.15, 0.55)
CLASSIC_REVEALED_EDGE_MIX_RANGE = (0.10, 0.45)

WINDOWS7_LIGHTING_MULTIPLIER_RANGE = (0.50, 1.50)
WINDOWS7_COVERED_EDGE_MIX_RANGE = (0.20, 0.60)
WINDOWS7_REVEALED_EDGE_MIX_RANGE = (0.10, 0.40)

MICROSOFT_GRADIENT_MULTIPLIER_RANGE = (0.50, 1.75)
MICROSOFT_COVERED_EDGE_MIX_RANGE = (0.20, 0.60)
MICROSOFT_REVEALED_EDGE_MIX_RANGE = (0.15, 0.55)
MICROSOFT_GAP_MIX_RANGE = (0.40, 0.80)
MICROSOFT_FLAG_SURFACE_TINT_PROBABILITY = 0.50
MICROSOFT_FLAG_SURFACE_MIX_RANGE = (0.20, 0.60)

GOOGLE_CHECKERBOARD_MIX_RANGE = (0.04, 0.18)
GOOGLE_BOUNDARY_MIX_RANGE = (0.10, 0.30)

FLAT_EDGE_MIX_RANGE = (0.15, 0.40)
ROUNDED_GAP_MIX_RANGE = (0.15, 0.40)
ROUNDED_GAP_DIRECTION_WEIGHTS = {"darker": 0.70, "brighter": 0.30}

# Categories organize the inventory only; selection is uniform over all pairs.
PREDEFINED_SURFACE_PALETTES = {
    "neutral": (
        ("#969696", "#dedede"), ("#b0b0b0", "#eeeeee"),
        ("#777777", "#bcbcbc"), ("#999da3", "#dfe3e8"),
        ("#ada498", "#e8e0d5"), ("#92998f", "#dce1d9"),
    ),
    "muted": (
        ("#8098af", "#dce6ef"), ("#8da58b", "#dee8d9"),
        ("#b19ca6", "#e9dfe5"), ("#b9a589", "#ece1d2"),
        ("#8b9fa0", "#dbe8e8"), ("#9e94b2", "#e5e0ef"),
    ),
    "pastel": (
        ("#a9c7e6", "#edf4fc"), ("#b0cab8", "#e7f4e9"),
        ("#e5b6c8", "#f8e8ee"), ("#c6b5e0", "#f1e9fa"),
    ),
    "vibrant": (
        ("#448aca", "#d3e9fa"), ("#86b94b", "#e5f2ce"),
        ("#cd8053", "#f6e0ce"), ("#a273c6", "#e8dcf5"),
    ),
    "warm": (
        ("#c49a50", "#f5e6bb"), ("#cf9875", "#f8e2d0"),
        ("#b8a078", "#ece0c7"), ("#999b59", "#e5e8c3"),
        ("#b97666", "#f0dcd3"), ("#77604b", "#382b23"),
    ),
    "dark": (
        ("#626262", "#2c2c2c"), ("#50637b", "#252e3a"),
        ("#4e6759", "#24332a"), ("#6f5a77", "#33283a"),
    ),
}


def linearize_srgb(channel: float) -> float:
    """Convert an encoded sRGB channel in [0, 1] to linear light."""
    if not 0 <= channel <= 1:
        raise ValueError("sRGB channel must be between 0 and 1")
    return channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4


def _encoded_luminance(channels: tuple[float, float, float]) -> float:
    red, green, blue = (linearize_srgb(channel) for channel in channels)
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def relative_luminance(color: str) -> float:
    """Calculate relative luminance of an opaque #RRGGBB sRGB color."""
    if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
        raise ValueError("color must be #RRGGBB")
    try:
        channels = tuple(int(color[index:index + 2], 16) / 255 for index in (1, 3, 5))
    except ValueError as exc:
        raise ValueError("color must be #RRGGBB") from exc
    return _encoded_luminance(channels)


def contrast_ratio(first: str, second: str) -> float:
    """Return the WCAG relative luminance contrast ratio of two colors."""
    first_luminance = relative_luminance(first)
    second_luminance = relative_luminance(second)
    return (max(first_luminance, second_luminance) + 0.05) / (min(first_luminance, second_luminance) + 0.05)


def color_at_luminance(hue: float, saturation: float, target: float) -> str:
    """Find HLS lightness at a target relative luminance and quantize to sRGB."""
    if not 0 <= hue <= 1 or not 0 <= saturation <= 1 or not 0 <= target <= 1:
        raise ValueError("hue, saturation and target must be between 0 and 1")
    low, high = 0.0, 1.0
    for _ in range(24):
        lightness = (low + high) / 2
        if _encoded_luminance(hls_to_rgb(hue, lightness, saturation)) < target:
            low = lightness
        else:
            high = lightness
    channels = hls_to_rgb(hue, (low + high) / 2, saturation)
    return '#' + bytes(round(channel * 255) for channel in channels).hex()


def _weighted_choice(rng: Random, weights: dict[str, float]) -> str:
    return rng.choices(tuple(weights), weights=tuple(weights.values()), k=1)[0]


def _valid_surface_palette(palette: BoardPalette, theme: str) -> bool:
    covered = relative_luminance(palette.covered)
    revealed = relative_luminance(palette.revealed)
    if theme == 'light':
        covered_range, revealed_range, gap = (
            LIGHT_COVERED_LUMINANCE_RANGE, LIGHT_REVEALED_LUMINANCE_RANGE, LIGHT_MIN_LUMINANCE_GAP,
        )
        separation = revealed - covered
    elif theme == 'dark':
        covered_range, revealed_range, gap = (
            DARK_COVERED_LUMINANCE_RANGE, DARK_REVEALED_LUMINANCE_RANGE, DARK_MIN_LUMINANCE_GAP,
        )
        separation = covered - revealed
    else:
        raise ValueError(f'Unknown color theme: {theme}')
    return (covered_range[0] <= covered <= covered_range[1]
            and revealed_range[0] <= revealed <= revealed_range[1]
            and separation >= gap and palette.covered != palette.revealed)


def sample_predefined_palette(rng: Random) -> BoardPalette:
    """Sample uniformly across the complete predefined inventory."""
    pairs = tuple(pair for category in PREDEFINED_SURFACE_PALETTES.values() for pair in category)
    covered, revealed = rng.choice(pairs)
    return BoardPalette(covered=covered, revealed=revealed)


def generate_surface_palette(
    rng: Random, *, theme: str | None = None, saturation_category: str | None = None,
) -> BoardPalette:
    """Generate a primary palette; optional selections enable controlled inspection."""
    theme = _weighted_choice(rng, COLOR_THEME_WEIGHTS) if theme is None else theme
    saturation_category = (
        _weighted_choice(rng, SURFACE_SATURATION_WEIGHTS)
        if saturation_category is None else saturation_category
    )
    if theme not in COLOR_THEME_WEIGHTS or saturation_category not in SURFACE_SATURATION_RANGES:
        raise ValueError('Unknown color theme or saturation category')
    if theme == 'light':
        covered_range, revealed_range, gap = (
            LIGHT_COVERED_LUMINANCE_RANGE, LIGHT_REVEALED_LUMINANCE_RANGE, LIGHT_MIN_LUMINANCE_GAP,
        )
    else:
        covered_range, revealed_range, gap = (
            DARK_COVERED_LUMINANCE_RANGE, DARK_REVEALED_LUMINANCE_RANGE, DARK_MIN_LUMINANCE_GAP,
        )
    for _ in range(100):
        covered_hue = rng.random()
        revealed_hue = (covered_hue + rng.uniform(*SURFACE_HUE_OFFSET_RANGE) / 360.0) % 1.0
        saturation_range = SURFACE_SATURATION_RANGES[saturation_category]
        covered_saturation = rng.uniform(*saturation_range)
        revealed_saturation = rng.uniform(*saturation_range)
        if theme == 'light':
            covered_target = rng.uniform(covered_range[0], min(covered_range[1], revealed_range[1] - gap))
            revealed_target = rng.uniform(max(revealed_range[0], covered_target + gap), revealed_range[1])
        else:
            covered_target = rng.uniform(max(covered_range[0], revealed_range[0] + gap), covered_range[1])
            revealed_target = rng.uniform(revealed_range[0], min(revealed_range[1], covered_target - gap))
        palette = BoardPalette(
            covered=color_at_luminance(covered_hue, covered_saturation, covered_target),
            revealed=color_at_luminance(revealed_hue, revealed_saturation, revealed_target),
        )
        if _valid_surface_palette(palette, theme):
            return palette
    raise RuntimeError('Could not generate a valid quantized surface palette')


def sample_surface_palette(rng: Random) -> BoardPalette | None:
    """Sample primary colors, or return None for the existing style theme."""
    mode = _weighted_choice(rng, COLOR_MODE_WEIGHTS)
    if mode == 'default':
        return None
    if mode == 'predefined':
        return sample_predefined_palette(rng)
    return generate_surface_palette(rng)


def mix_rgb(source: str, target: str, strength: float) -> str:
    """Mix encoded sRGB channels, rounding to 8-bit RGB as the renderer does."""
    if not 0 <= strength <= 1:
        raise ValueError('Mixing strength must be between 0 and 1')
    for color in (source, target):
        if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
            raise ValueError('Color must be #RRGGBB')
    source_channels = bytes.fromhex(source[1:])
    target_channels = bytes.fromhex(target[1:])
    channels = [round(first + (second - first) * strength)
                for first, second in zip(source_channels, target_channels)]
    return '#' + bytes(channels).hex()


def derive_classic_colors(
    palette: BoardPalette, highlight_strength: float, shadow_strength: float, revealed_edge_strength: float,
) -> BoardPalette:
    """Derive the Classic covered bevel and revealed border colors."""
    return palette.model_copy(update={
        'covered_highlight': mix_rgb(palette.covered, '#ffffff', highlight_strength),
        'covered_edge': mix_rgb(palette.covered, '#000000', shadow_strength),
        'revealed_edge': mix_rgb(palette.revealed, '#000000', revealed_edge_strength),
    })


def derive_windows7_colors(
    palette: BoardPalette, lighting_multiplier: float, covered_edge_strength: float,
    revealed_edge_strength: float,
) -> BoardPalette:
    """Derive Windows 7 lighting endpoints and edges from primary colors."""
    return palette.model_copy(update={
        'covered_dark': mix_rgb(palette.covered, '#000000', COVERED_DARK_MIX * lighting_multiplier),
        'covered_light': mix_rgb(palette.covered, '#ffffff', COVERED_LIGHT_MIX * lighting_multiplier),
        'revealed_dark': mix_rgb(palette.revealed, '#000000', REVEALED_DARK_MIX * lighting_multiplier),
        'revealed_light': mix_rgb(palette.revealed, '#ffffff', REVEALED_LIGHT_MIX * lighting_multiplier),
        'covered_edge': mix_rgb(palette.covered, '#000000', covered_edge_strength),
        'revealed_edge': mix_rgb(palette.revealed, '#000000', revealed_edge_strength),
    })


def derive_microsoft_colors(
    palette: BoardPalette, gradient_multiplier: float, covered_edge_strength: float,
    revealed_edge_strength: float, gap_strength: float, flag_tint_strength: float,
) -> BoardPalette:
    """Derive Microsoft rims, outlines, gap and flag surface from primary colors."""
    flag_surface = mix_rgb(palette.covered, FLAG_TINT_COLOR, flag_tint_strength)
    midpoint = mix_rgb(palette.covered, palette.revealed, 0.5)
    return palette.model_copy(update={
        'covered_rim': mix_rgb(palette.covered, '#000000', COVERED_RIM_MIX * gradient_multiplier),
        'revealed_rim': mix_rgb(palette.revealed, '#000000', REVEALED_RIM_MIX * gradient_multiplier),
        'flag_surface': flag_surface,
        'flag_rim': mix_rgb(flag_surface, '#000000', COVERED_RIM_MIX * gradient_multiplier),
        'covered_edge': mix_rgb(palette.covered, '#000000', covered_edge_strength),
        'revealed_edge': mix_rgb(palette.revealed, '#000000', revealed_edge_strength),
        'flag_edge': mix_rgb(flag_surface, '#000000', covered_edge_strength),
        'gap_background': mix_rgb(midpoint, '#000000', gap_strength),
    })


def derive_flat_edges(palette: BoardPalette, strength: float) -> BoardPalette:
    """Set both Flat edges to the darker primary color mixed toward black."""
    darker = min((palette.covered, palette.revealed), key=relative_luminance)
    edge = mix_rgb(darker, '#000000', strength)
    return palette.model_copy(update={'covered_edge': edge, 'revealed_edge': edge})


def derive_rounded_gap(palette: BoardPalette, strength: float, direction: str) -> BoardPalette:
    """Set the Rounded gap from the luminance-extreme primary color."""
    surfaces = (palette.covered, palette.revealed)
    if direction == 'darker':
        source = min(surfaces, key=relative_luminance)
        target = '#000000'
    elif direction == 'brighter':
        source = max(surfaces, key=relative_luminance)
        target = '#ffffff'
    else:
        raise ValueError(f'Unknown gap direction: {direction}')
    return palette.model_copy(update={'gap_background': mix_rgb(source, target, strength)})


def derive_google_checkerboard(palette: BoardPalette, strength: float) -> BoardPalette:
    """Derive and validate both quantized checkerboard colors at one strength.

    The two primary luminance ranges must remain strictly ordered. Arbitrary
    explicit palettes, including black or equal-luminance surfaces, may be
    incompatible with this policy.
    """
    covered_alt = mix_rgb(palette.covered, '#000000', strength)
    revealed_alt = mix_rgb(palette.revealed, '#000000', strength)
    covered = relative_luminance(palette.covered)
    revealed = relative_luminance(palette.revealed)
    covered_alt_y = relative_luminance(covered_alt)
    revealed_alt_y = relative_luminance(revealed_alt)
    if covered < revealed:
        ordered = max(covered, covered_alt_y) < min(revealed, revealed_alt_y)
    else:
        ordered = covered > revealed and min(covered, covered_alt_y) > max(revealed, revealed_alt_y)
    if (covered_alt == palette.covered or revealed_alt == palette.revealed or not ordered):
        raise ValueError(f'Google checkerboard strength {strength:.6f} is incompatible with primary colors')
    return palette.model_copy(update={'covered_alt': covered_alt, 'revealed_alt': revealed_alt})


def derive_google_boundary(palette: BoardPalette, strength: float) -> BoardPalette:
    """Derive the boundary from an already finalized covered alternate."""
    if palette.covered_alt is None:
        raise ValueError('Google boundary requires a covered alternate color')
    boundary = mix_rgb(palette.covered_alt, '#000000', strength)
    return palette.model_copy(update={'boundary': boundary})


def _feasible_google_checkerboard(palette: BoardPalette, requested: float) -> BoardPalette:
    """Try the requested strength, then lower and, if needed, higher intervals.

    RGB mixing is piecewise constant. Checking each rounding transition and
    each interval midpoint avoids skipping a narrow feasible quantized result.
    """
    minimum, maximum = GOOGLE_CHECKERBOARD_MIX_RANGE
    if not minimum <= requested <= maximum:
        raise ValueError('Google checkerboard strength is outside the sampling range')
    try:
        return derive_google_checkerboard(palette, requested)
    except ValueError:
        pass
    transitions = {minimum, requested, maximum}
    for color in (palette.covered, palette.revealed):
        for channel in bytes.fromhex(color[1:]):
            if channel:
                for step in range(channel):
                    strength = (step + 0.5) / channel
                    if minimum < strength < maximum:
                        transitions.add(strength)
    points = sorted(transitions, reverse=True)
    candidates = []
    lower_candidates = []
    higher_candidates = []
    for upper, lower in zip(points, points[1:]):
        for strength in ((upper + lower) / 2, lower, upper):
            if strength < requested:
                lower_candidates.append(strength)
            elif strength > requested:
                higher_candidates.append(strength)
    candidates.extend(sorted(set(lower_candidates), reverse=True))
    # Very dark explicit colors can quantize identically at low strengths.
    candidates.extend(sorted(set(higher_candidates)))
    for strength in candidates:
        try:
            return derive_google_checkerboard(palette, strength)
        except ValueError:
            continue
    raise ValueError(
        f'No feasible Google checkerboard strength in [{minimum}, {maximum}] '
        f'for {palette.covered} and {palette.revealed}'
    )


def sample_auxiliary_colors(style: str, palette: BoardPalette | None, rng: Random) -> BoardPalette | None:
    """Derive style-specific auxiliary surfaces, leaving default themes alone."""
    if palette is None:
        return None
    if style == 'classic':
        highlight = rng.uniform(*CLASSIC_HIGHLIGHT_MIX_RANGE)
        shadow = rng.uniform(*CLASSIC_SHADOW_MIX_RANGE)
        revealed_edge = rng.uniform(*CLASSIC_REVEALED_EDGE_MIX_RANGE)
        return derive_classic_colors(palette, highlight, shadow, revealed_edge)
    if style == 'windows7':
        multiplier = rng.uniform(*WINDOWS7_LIGHTING_MULTIPLIER_RANGE)
        covered_edge = rng.uniform(*WINDOWS7_COVERED_EDGE_MIX_RANGE)
        revealed_edge = rng.uniform(*WINDOWS7_REVEALED_EDGE_MIX_RANGE)
        return derive_windows7_colors(palette, multiplier, covered_edge, revealed_edge)
    if style == 'flat':
        return derive_flat_edges(palette, rng.uniform(*FLAT_EDGE_MIX_RANGE))
    if style == 'rounded':
        direction = _weighted_choice(rng, ROUNDED_GAP_DIRECTION_WEIGHTS)
        strength = rng.uniform(*ROUNDED_GAP_MIX_RANGE)
        return derive_rounded_gap(palette, strength, direction)
    if style == 'google':
        checkerboard_strength = rng.uniform(*GOOGLE_CHECKERBOARD_MIX_RANGE)
        checkerboard = _feasible_google_checkerboard(palette, checkerboard_strength)
        boundary_strength = rng.uniform(*GOOGLE_BOUNDARY_MIX_RANGE)
        return derive_google_boundary(checkerboard, boundary_strength)
    if style == 'microsoft':
        gradient = rng.uniform(*MICROSOFT_GRADIENT_MULTIPLIER_RANGE)
        covered_edge = rng.uniform(*MICROSOFT_COVERED_EDGE_MIX_RANGE)
        revealed_edge = rng.uniform(*MICROSOFT_REVEALED_EDGE_MIX_RANGE)
        gap = rng.uniform(*MICROSOFT_GAP_MIX_RANGE)
        tint = (rng.uniform(*MICROSOFT_FLAG_SURFACE_MIX_RANGE)
                if rng.random() < MICROSOFT_FLAG_SURFACE_TINT_PROBABILITY else 0.0)
        return derive_microsoft_colors(palette, gradient, covered_edge, revealed_edge, gap, tint)
    raise ValueError(f'Unknown style: {style}')


def rgb_to_oklab(color: str) -> tuple[float, float, float]:
    """Convert opaque sRGB #RRGGBB to standard OKLab coordinates."""
    if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
        raise ValueError('color must be #RRGGBB')
    red, green, blue = (linearize_srgb(value / 255) for value in bytes.fromhex(color[1:]))
    l = 0.4122214708 * red + 0.5363325363 * green + 0.0514459929 * blue
    m = 0.2119034982 * red + 0.6806995451 * green + 0.1073969566 * blue
    s = 0.0883024619 * red + 0.2817188376 * green + 0.6299787005 * blue
    l, m, s = l ** (1 / 3), m ** (1 / 3), s ** (1 / 3)
    return (0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s,
            1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s,
            0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)


def oklab_color_distance(first: str, second: str) -> float:
    """Euclidean distance in normalized OKLab space."""
    a, b = rgb_to_oklab(first), rgb_to_oklab(second)
    return sum((left - right) ** 2 for left, right in zip(a, b)) ** 0.5
