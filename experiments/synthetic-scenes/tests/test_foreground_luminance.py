"""Deterministic foreground luminance limits and directional quantization."""

import random
import re

import pytest

from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS, MEDIUM_COLORS
from synthetic_scenes.minesweeper.color_sampling import (
    DARK_FOREGROUND_MAX_LUMINANCE, LIGHT_FOREGROUND_MIN_LUMINANCE,
    limit_foreground_luminance, relative_luminance,
)


def test_limits_and_unchanged_general_inventories():
    assert DARK_FOREGROUND_MAX_LUMINANCE == 0.08
    assert LIGHT_FOREGROUND_MIN_LUMINANCE == 0.65
    assert tuple(map(len, (DARK_COLORS, MEDIUM_COLORS, LIGHT_COLORS))) == (18, 18, 18)
    assert len(set(DARK_COLORS + MEDIUM_COLORS + LIGHT_COLORS)) == 54


@pytest.mark.parametrize('color,group', [('#000000', 'dark'), ('#202020', 'dark'),
                                        ('#ffffff', 'light'), ('#eeeeee', 'light'),
                                        ('#E0E0FF', 'light')])
def test_valid_colors_are_preserved_exactly(color, group):
    assert limit_foreground_luminance(color, group) == color


@pytest.mark.parametrize('color', ['#ffffff', '#ff0000', '#00ff00', '#0000ff', '#808080', '#95901d'])
@pytest.mark.parametrize('group', ['dark', 'light'])
def test_quantized_limits_determinism_and_idempotence(color, group):
    before_state = random.getstate()
    result = limit_foreground_luminance(color, group)
    assert random.getstate() == before_state
    assert result == limit_foreground_luminance(color, group)
    assert result == limit_foreground_luminance(result, group)
    assert re.fullmatch(r'#[0-9a-f]{6}', result)
    luminance = relative_luminance(result)
    if group == 'dark':
        assert luminance <= DARK_FOREGROUND_MAX_LUMINANCE + 1e-12
    else:
        assert luminance >= LIGHT_FOREGROUND_MIN_LUMINANCE - 1e-12
    if color == '#808080':
        assert result[1:3] == result[3:5] == result[5:7]


def test_both_extremes_and_input_validation():
    assert limit_foreground_luminance('#000000', 'light') != '#000000'
    assert limit_foreground_luminance('#ffffff', 'dark') != '#ffffff'
    with pytest.raises(ValueError):
        limit_foreground_luminance('#123456', 'medium')
    with pytest.raises(ValueError):
        limit_foreground_luminance('#bad', 'dark')
