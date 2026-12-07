"""Exact comparisons with the original hexadecimal lightness search."""

import math
from random import Random

import pytest

from synthetic_scenes.color.hex import (
    _adjust_lightness_cached,
    adjust_lightness,
    hex_to_rgb,
    mix_rgb,
)
from synthetic_scenes.color.math import srgb_to_oklab


def _original_adjust_lightness(color, delta):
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


def test_matches_original_for_rendering_colors_grays_and_random_samples():
    rng = Random(42)
    colors = ["#c6c6c6", "#b8c9dc", "#b9cdb9", "#d5c8b2", "#808080",
              "#a8b1ce", "#e6f5fa", "#a1cda0", "#edffeb", "#ABCDEF",
              "#000000", "#ffffff", "#FF0000", "#00ff00", "#0000ff"]
    colors += [f"#{value:02x}{value:02x}{value:02x}" for value in range(256)]
    colors += [f"#{rng.getrandbits(24):06x}" for _ in range(256)]
    deltas = (-2.0, -0.15, -0.06, -0.00001, 0.0, 0.00001, 0.08, 0.12, 0.15, 2.0)
    for color in colors:
        for delta in deltas:
            assert adjust_lightness(color, delta) == _original_adjust_lightness(color, delta)


def test_near_lightness_ties_match_original():
    for value in range(255):
        color = f"#{value:02x}{value:02x}{value:02x}"
        other = f"#{value + 1:02x}{value + 1:02x}{value + 1:02x}"
        initial = srgb_to_oklab(hex_to_rgb(color))[0]
        adjacent = srgb_to_oklab(hex_to_rgb(other))[0]
        midpoint = (adjacent - initial) / 2
        for delta in (midpoint, math.nextafter(midpoint, -math.inf),
                      math.nextafter(midpoint, math.inf)):
            assert adjust_lightness(color, delta) == _original_adjust_lightness(color, delta)


@pytest.mark.parametrize("color,delta", [
    ("#xyzxyz", 0.08), ("#123", 0.08), (None, 0.08), ([], 0.08),
    ("#123456", math.nan), ("#123456", math.inf), ("#123456", -math.inf),
    ("#123456", []), ([], math.nan),
])
def test_invalid_inputs_match_original_before_cache_access(color, delta):
    _adjust_lightness_cached.cache_clear()
    adjust_lightness("#123456", 0.08)
    before = _adjust_lightness_cached.cache_info()
    with pytest.raises(Exception) as expected:
        _original_adjust_lightness(color, delta)
    with pytest.raises(type(expected.value)) as actual:
        adjust_lightness(color, delta)
    assert str(actual.value) == str(expected.value)
    assert _adjust_lightness_cached.cache_info() == before


def test_unhashable_string_subclass_remains_supported():
    class UnhashableString(str):
        __hash__ = None

    color = UnhashableString("#ABCDEF")
    assert adjust_lightness(color, 0.08) == _original_adjust_lightness(color, 0.08)
    assert adjust_lightness(color, 0) is color


def test_cache_cold_warm_case_and_bound():
    _adjust_lightness_cached.cache_clear()
    assert adjust_lightness("#ABCDEF", 0) == "#ABCDEF"
    assert adjust_lightness("#abcdef", 0) == "#abcdef"
    cold = adjust_lightness("#ABCDEF", 0.08)
    assert cold == _original_adjust_lightness("#ABCDEF", 0.08)
    assert adjust_lightness("#ABCDEF", 0.08) == cold
    assert _adjust_lightness_cached.cache_info().hits == 1
    assert adjust_lightness("#abcdef", 0.08) == cold
    assert _adjust_lightness_cached.cache_info().misses == 2
    for value in range(4097):
        adjust_lightness(f"#{value:06x}", 0.08)
    info = _adjust_lightness_cached.cache_info()
    assert info.maxsize == 4096
    assert info.currsize == 4096
    _adjust_lightness_cached.cache_clear()
