"""Shared primary surface colors, independent of style and dataset policy."""

from random import Random
import math
import re

from .palette import BoardPalette
from .color_perturbation import perturb_palette
from .color_palettes import DARK_COLORS, LIGHT_COLORS


COLOR_MODE_WEIGHTS = {"default": 0.30, "predefined": 0.70}
COLOR_THEME_WEIGHTS = {"light": 0.80, "dark": 0.20}

# Categories remain available to the existing inspection notebooks.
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


# The warm category contains one dark pair. Sampling is uniform within each theme.
SURFACE_PALETTES_BY_THEME = {
    'light': (
        PREDEFINED_SURFACE_PALETTES['neutral'] + PREDEFINED_SURFACE_PALETTES['muted']
        + PREDEFINED_SURFACE_PALETTES['pastel'] + PREDEFINED_SURFACE_PALETTES['vibrant']
        + PREDEFINED_SURFACE_PALETTES['warm'][:-1]
    ),
    'dark': PREDEFINED_SURFACE_PALETTES['dark'] + PREDEFINED_SURFACE_PALETTES['warm'][-1:],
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


FOREGROUND_BACKGROUND_LUMINANCE_THRESHOLD = 0.25
DARK_FOREGROUND_MAX_LUMINANCE = 0.08
LIGHT_FOREGROUND_MIN_LUMINANCE = 0.65


def foreground_colors(background: str) -> tuple[str, ...]:
    """Choose a foreground inventory from the primary background luminance."""
    if relative_luminance(background) < FOREGROUND_BACKGROUND_LUMINANCE_THRESHOLD:
        return LIGHT_COLORS
    return DARK_COLORS


def _encode_linear_channels(channels: list[float], quantize) -> str:
    def encode(channel: float) -> float:
        return 12.92 * channel if channel <= 0.0031308 else 1.055 * channel ** (1 / 2.4) - 0.055

    encoded = [max(0, min(255, quantize(encode(channel) * 255))) for channel in channels]
    return "#" + bytes(encoded).hex()


def limit_max_luminance(color: str, maximum: float) -> str:
    """Proportionally darken linear RGB, rounding down to respect a maximum."""
    if not 0 <= maximum <= 1:
        raise ValueError("maximum luminance must be between 0 and 1")
    luminance = relative_luminance(color)
    if luminance <= maximum:
        return color
    channels = [linearize_srgb(channel / 255) for channel in bytes.fromhex(color[1:])]
    factor = maximum / luminance
    return _encode_linear_channels([channel * factor for channel in channels], math.floor)


def limit_foreground_luminance(color: str, brightness_group: str) -> str:
    """Limit foreground luminance in linear RGB, without changing valid colors.

    Directional channel quantization keeps corrected colors within the envelope.
    This deterministic step also applies when HLS perturbation was not selected.
    """
    if brightness_group not in ("dark", "light"):
        raise ValueError("brightness_group must be 'dark' or 'light'")
    if brightness_group == "dark":
        return limit_max_luminance(color, DARK_FOREGROUND_MAX_LUMINANCE)
    luminance = relative_luminance(color)
    if luminance >= LIGHT_FOREGROUND_MIN_LUMINANCE:
        return color
    channels = [linearize_srgb(channel / 255) for channel in bytes.fromhex(color[1:])]
    strength = (LIGHT_FOREGROUND_MIN_LUMINANCE - luminance) / (1.0 - luminance)
    channels = [channel + (1.0 - channel) * strength for channel in channels]
    return _encode_linear_channels(channels, math.ceil)


def contrast_ratio(first: str, second: str) -> float:
    """Return the WCAG relative luminance contrast ratio of two colors."""
    first_luminance = relative_luminance(first)
    second_luminance = relative_luminance(second)
    return (max(first_luminance, second_luminance) + 0.05) / (min(first_luminance, second_luminance) + 0.05)


def _weighted_choice(rng: Random, weights: dict[str, float]) -> str:
    return rng.choices(tuple(weights), weights=tuple(weights.values()), k=1)[0]


def sample_predefined_palette(rng: Random) -> BoardPalette:
    """Choose a theme and a pair, then optionally perturb both colors together."""
    theme = _weighted_choice(rng, COLOR_THEME_WEIGHTS)
    pair = rng.choice(SURFACE_PALETTES_BY_THEME[theme])
    covered, revealed = perturb_palette(pair, rng)
    return BoardPalette(covered=covered, revealed=revealed)


def sample_surface_palette(rng: Random) -> BoardPalette | None:
    """Sample a predefined primary pair, or keep the style's default colors."""
    if _weighted_choice(rng, COLOR_MODE_WEIGHTS) == 'default':
        return None
    return sample_predefined_palette(rng)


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
