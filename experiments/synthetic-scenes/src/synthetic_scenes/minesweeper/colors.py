"""Deterministic sRGB color and luminance utilities."""

import math
import re

from .color_palettes import DARK_COLORS, LIGHT_COLORS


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


def mix_rgb(source: str, target: str, strength: float) -> str:
    """Mix encoded sRGB channels, rounding to 8-bit RGB as the renderer does."""
    if not 0 <= strength <= 1:
        raise ValueError('Mixing strength must be between 0 and 1')
    for color in (source, target):
        if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
            raise ValueError('Color must be #RRGGBB')
    return _mix_encoded(source, target, strength)


def _mix_encoded(source: str, target: str, strength: float) -> str:
    """Interpolate encoded channels using the renderer's permissive inputs."""
    source_channels = bytes.fromhex(source.lstrip("#"))
    target_channels = bytes.fromhex(target.lstrip("#"))
    channels = [round(first + (second - first) * strength)
                for first, second in zip(source_channels, target_channels)]
    return "#" + bytes(channels).hex()
