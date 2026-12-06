"""Deterministic sRGB color and luminance utilities."""

import re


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
