"""Hexadecimal sRGB color representation and encoded-channel mixing."""

import math
import re

from .math import contrast_ratio, relative_luminance, srgb_to_oklab


def hex_to_rgb(color: str) -> tuple[float, float, float]:
    """Convert an opaque #RRGGBB color to normalized sRGB channels."""
    if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
        raise ValueError("color must be #RRGGBB")
    return tuple(int(color[index:index + 2], 16) / 255 for index in (1, 3, 5))


def hex_relative_luminance(color: str) -> float:
    """Calculate relative luminance of an opaque #RRGGBB sRGB color."""
    return relative_luminance(hex_to_rgb(color))


def hex_contrast_ratio(first: str, second: str) -> float:
    """Return the WCAG contrast ratio of two opaque #RRGGBB colors."""
    return contrast_ratio(hex_to_rgb(first), hex_to_rgb(second))


def readable_foreground(
    foreground: str,
    background: str,
    minimum_contrast: float = 4.5,
) -> str:
    """Preserve a readable foreground or select a contrasting fallback."""
    if hex_contrast_ratio(foreground, background) >= minimum_contrast:
        return foreground

    return max(
        ("#000000", "#FFFFFF"),
        key=lambda color: hex_contrast_ratio(color, background),
    )


def mix_rgb(source: str, target: str, strength: float) -> str:
    """Mix encoded sRGB channels, rounding to 8-bit RGB as the renderer does."""
    if not 0 <= strength <= 1:
        raise ValueError('Mixing strength must be between 0 and 1')
    for color in (source, target):
        if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
            raise ValueError('Color must be #RRGGBB')
    return _mix_encoded(source, target, strength)


def adjust_lightness(color: str, delta: float) -> str:
    """Mix toward white or black to approach a clamped OKLab lightness target."""
    initial = srgb_to_oklab(hex_to_rgb(color))[0]
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    if delta == 0:
        return color

    target = max(0.0, min(1.0, initial + delta))
    endpoint = "#ffffff" if delta > 0 else "#000000"
    low, high = 0.0, 1.0
    for _ in range(32):
        middle = (low + high) / 2
        candidate = mix_rgb(color, endpoint, middle)
        lightness = srgb_to_oklab(hex_to_rgb(candidate))[0]
        if (lightness < target) == (delta > 0):
            low = middle
        else:
            high = middle

    candidates = (mix_rgb(color, endpoint, low), mix_rgb(color, endpoint, high))
    return min(candidates, key=lambda value: abs(srgb_to_oklab(hex_to_rgb(value))[0] - target))


def _mix_encoded(source: str, target: str, strength: float) -> str:
    """Interpolate encoded channels using the renderer's permissive inputs."""
    source_channels = bytes.fromhex(source.lstrip("#"))
    target_channels = bytes.fromhex(target.lstrip("#"))
    channels = [round(first + (second - first) * strength)
                for first, second in zip(source_channels, target_channels)]
    return "#" + bytes(channels).hex()


