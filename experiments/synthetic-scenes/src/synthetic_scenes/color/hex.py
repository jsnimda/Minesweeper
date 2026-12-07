"""Hexadecimal sRGB color representation and encoded-channel mixing."""

import math
import re
from functools import lru_cache

from .math import contrast_ratio, relative_luminance, srgb_to_linear


_SRGB_LINEAR = tuple(srgb_to_linear((channel / 255,))[0] for channel in range(256))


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
    if not isinstance(color, str) or re.fullmatch(r'#[0-9a-fA-F]{6}', color) is None:
        raise ValueError("color must be #RRGGBB")
    if not math.isfinite(delta):
        raise ValueError("delta must be finite")
    if delta == 0:
        return color

    # Some float-compatible or str subclass inputs can be unhashable. They were
    # accepted before caching, so calculate those without inserting a cache key.
    try:
        hash((color, delta))
    except TypeError:
        return _adjust_lightness_cached.__wrapped__(color, delta)
    return _adjust_lightness_cached(color, delta)


def _rgb_lightness(rgb: tuple[int, int, int]) -> float:
    """Calculate the lightness component using the production OKLab formula."""
    r, g, b = (_SRGB_LINEAR[channel] for channel in rgb)
    # Keep these expressions in the same order as math._linear_to_oklab_components.
    l = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b
    l, m, s = (math.copysign(abs(x) ** (1 / 3), x) for x in (l, m, s))
    return 0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s


@lru_cache(maxsize=4096, typed=True)
def _adjust_lightness_cached(color: str, delta: float) -> str:
    rgb = tuple(bytes.fromhex(color[1:]))
    initial = _rgb_lightness(rgb)
    target = max(0.0, min(1.0, initial + delta))
    endpoint = 255 if delta > 0 else 0
    differences = tuple(endpoint - channel for channel in rgb)
    values = {rgb: initial}

    def candidate(strength):
        return tuple(round(channel + difference * strength)
                     for channel, difference in zip(rgb, differences))

    def lightness(value):
        if value not in values:
            values[value] = _rgb_lightness(value)
        return values[value]

    low, high = 0.0, 1.0
    for _ in range(32):
        middle = (low + high) / 2
        if (lightness(candidate(middle)) < target) == (delta > 0):
            low = middle
        else:
            high = middle

    candidates = (candidate(low), candidate(high))
    result = min(candidates, key=lambda value: abs(lightness(value) - target))
    return "#" + bytes(result).hex()


def _mix_encoded(source: str, target: str, strength: float) -> str:
    """Interpolate encoded channels using the renderer's permissive inputs."""
    source_channels = bytes.fromhex(source.lstrip("#"))
    target_channels = bytes.fromhex(target.lstrip("#"))
    channels = [round(first + (second - first) * strength)
                for first, second in zip(source_channels, target_channels)]
    return "#" + bytes(channels).hex()


