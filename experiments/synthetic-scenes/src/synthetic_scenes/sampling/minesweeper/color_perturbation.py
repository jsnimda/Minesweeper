"""Mild HLS perturbations of encoded sRGB colors and shared palettes."""

from collections.abc import Iterable
from colorsys import hls_to_rgb, rgb_to_hls
from copy import deepcopy
import math
from random import Random


COLOR_PERTURBATION_PROBABILITY = 0.5
COLOR_HUE_OFFSET_RANGE = (-20.0, 20.0)
COLOR_SATURATION_MULTIPLIER_RANGE = (0.8, 1.2)
COLOR_LIGHTNESS_OFFSET_RANGE = (-0.05, 0.05)
DEFAULT_PERTURBATION_POLICY = {
    'probability': COLOR_PERTURBATION_PROBABILITY,
    'hue_offset_range': COLOR_HUE_OFFSET_RANGE,
    'saturation_multiplier_range': COLOR_SATURATION_MULTIPLIER_RANGE,
    'lightness_offset_range': COLOR_LIGHTNESS_OFFSET_RANGE,
}


def resolve_perturbation_policy(overrides=None):
    options = {} if overrides is None else overrides
    if not isinstance(options, dict) or options.keys() - DEFAULT_PERTURBATION_POLICY.keys():
        raise ValueError('Unknown color perturbation setting')
    policy = deepcopy(DEFAULT_PERTURBATION_POLICY | options)
    probability = policy['probability']
    if type(probability) not in (int, float) or not 0 <= probability <= 1:
        raise ValueError('Invalid color perturbation probability')
    for name in ('hue_offset_range', 'saturation_multiplier_range', 'lightness_offset_range'):
        bounds = policy[name]
        try:
            valid = (isinstance(bounds, (list, tuple)) and len(bounds) == 2
                     and all(type(value) in (int, float) and math.isfinite(value) for value in bounds)
                     and bounds[0] <= bounds[1]
                     and (name != 'saturation_multiplier_range' or bounds[0] >= 0))
        except OverflowError:
            valid = False
        if not valid:
            raise ValueError(f'Invalid color perturbation {name}')
    return policy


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


def _sample_parameters(rng: Random, policy=None) -> tuple[float, float, float]:
    policy = DEFAULT_PERTURBATION_POLICY if policy is None else policy
    return (
        rng.uniform(*policy['hue_offset_range']),
        rng.uniform(*policy['saturation_multiplier_range']),
        rng.uniform(*policy['lightness_offset_range']),
    )


def perturb_color(color: str, rng: Random, *, policy=None) -> str:
    """Optionally perturb one color using the caller's random generator."""
    probability = COLOR_PERTURBATION_PROBABILITY if policy is None else policy['probability']
    if rng.random() >= probability:
        return color
    return _apply_perturbation(color, *_sample_parameters(rng, policy))


def perturb_palette(colors: Iterable[str], rng: Random, *, policy=None) -> tuple[str, ...]:
    """Optionally apply one common perturbation to an ordered palette."""
    colors = tuple(colors)
    probability = COLOR_PERTURBATION_PROBABILITY if policy is None else policy['probability']
    if rng.random() >= probability:
        return colors
    parameters = _sample_parameters(rng, policy)
    return tuple(_apply_perturbation(color, *parameters) for color in colors)
