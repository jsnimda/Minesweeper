"""Mild HLS perturbations of encoded sRGB colors and shared palettes."""

from collections.abc import Iterable
from colorsys import hls_to_rgb, rgb_to_hls
from random import Random


COLOR_PERTURBATION_PROBABILITY = 0.5
COLOR_HUE_OFFSET_RANGE = (-20.0, 20.0)
COLOR_SATURATION_MULTIPLIER_RANGE = (0.8, 1.2)
COLOR_LIGHTNESS_OFFSET_RANGE = (-0.05, 0.05)


def _apply_perturbation(
    color: str, hue_offset: float, saturation_multiplier: float, lightness_offset: float,
) -> str:
    """Apply explicit parameters; hue offset is in degrees."""
    channels = tuple(channel / 255 for channel in bytes.fromhex(color[1:]))
    hue, lightness, saturation = rgb_to_hls(*channels)
    hue = (hue + hue_offset / 360.0) % 1.0
    saturation = max(0.0, min(1.0, saturation * saturation_multiplier))
    lightness = max(0.0, min(1.0, lightness + lightness_offset))
    channels = hls_to_rgb(hue, lightness, saturation)
    return '#' + bytes(round(channel * 255) for channel in channels).hex()


def _sample_parameters(rng: Random) -> tuple[float, float, float]:
    return (
        rng.uniform(*COLOR_HUE_OFFSET_RANGE),
        rng.uniform(*COLOR_SATURATION_MULTIPLIER_RANGE),
        rng.uniform(*COLOR_LIGHTNESS_OFFSET_RANGE),
    )


def perturb_color(color: str, rng: Random) -> str:
    """Optionally perturb one color using the caller's random generator."""
    if rng.random() >= COLOR_PERTURBATION_PROBABILITY:
        return color
    return _apply_perturbation(color, *_sample_parameters(rng))


def perturb_palette(colors: Iterable[str], rng: Random) -> tuple[str, ...]:
    """Optionally apply one common perturbation to an ordered palette."""
    colors = tuple(colors)
    if rng.random() >= COLOR_PERTURBATION_PROBABILITY:
        return colors
    parameters = _sample_parameters(rng)
    return tuple(_apply_perturbation(color, *parameters) for color in colors)
