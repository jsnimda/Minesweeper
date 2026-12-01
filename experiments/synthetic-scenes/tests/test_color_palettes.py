"""Checks for the curated shared color inventories."""

import re

import pytest

from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS, MEDIUM_COLORS
from synthetic_scenes.minesweeper.color_sampling import relative_luminance


@pytest.mark.parametrize('colors,lower,upper', [
    (DARK_COLORS, 0.0, 0.15),
    (MEDIUM_COLORS, 0.15, 0.45),
    (LIGHT_COLORS, 0.45, 1.000001),
])
def test_inventory(colors, lower, upper):
    assert isinstance(colors, tuple)
    assert len(colors) == 18
    for color in colors:
        assert re.fullmatch(r'#[0-9a-fA-F]{6}', color)
        assert lower <= relative_luminance(color) < upper


def test_inventories_are_distinct():
    assert len(set(DARK_COLORS + MEDIUM_COLORS + LIGHT_COLORS)) == 54
