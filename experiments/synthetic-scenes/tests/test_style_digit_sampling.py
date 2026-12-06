"""Built-in and explicit digit palettes in the renderer."""
import numpy as np
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.defaults import DIGIT_PALETTE_DEFAULTS
from synthetic_scenes.minesweeper.digit_palettes import builtin_digit_palette
from synthetic_scenes.minesweeper.renderer import STYLES, render_board
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style,expected", [
    ("classic", DIGIT_PALETTE_DEFAULTS["classic"]), ("windows7", DIGIT_PALETTE_DEFAULTS["windows7"]),
    ("microsoft", DIGIT_PALETTE_DEFAULTS["microsoft"]), ("google", DIGIT_PALETTE_DEFAULTS["google"]),
    ("flat", DIGIT_PALETTE_DEFAULTS["flat"]), ("rounded", DIGIT_PALETTE_DEFAULTS["rounded"]),
])

def test_authoritative_palette(style, expected):
    assert builtin_digit_palette(style) is expected
    assert len(expected) == 8

@pytest.mark.parametrize("style", STYLES)

@pytest.mark.usefixtures("prepared_fonts")

def test_builtin_and_explicit_board_rendering(style):
    game = generate_game(rows=1, columns=8, mine_count=0, status="new", seed=42)
    cells = np.arange(1, 9).reshape(1, 8)
    options = {"style": style, "cell_size": 24, "visible_cells": cells}
    default, metadata = render_board(game, **options)
    explicit, other = render_board(game, digit_palette=builtin_digit_palette(style), **options)
    assert default.tobytes() == explicit.tobytes() and metadata == other
    sampled = ("#123456",) * 8
    assert GameAppearance(style=style, digit_palette=sampled).digit_palette == sampled
    _, changed = render_board(game, digit_palette=sampled, font_family="Arimo", font_scale=.7, **options)
    assert metadata["boxes"] == changed["boxes"]
    assert metadata["cell_boxes"] == changed["cell_boxes"]
    assert changed["style_parameters"]["digit_palette"] == list(sampled)

@pytest.mark.usefixtures("prepared_fonts")

def test_windows7_theme_digit_colors_unchanged():
    game = generate_game(rows=1, columns=8, mine_count=0, status="new", seed=42)
    cells = np.arange(1, 9).reshape(1, 8)
    for theme in ("default", "blue", "green"):
        _, meta = render_board(game, style="windows7", theme=theme, visible_cells=cells)
        assert meta["style_parameters"]["digit_palette"] == list(DIGIT_PALETTE_DEFAULTS["windows7"])


def test_all_six_builtin_digit_palettes_are_distinct():
    assert builtin_digit_palette("classic") != builtin_digit_palette("windows7")
    assert len({builtin_digit_palette(style) for style in STYLES}) == 6


def test_default_digit_palette_values():
    assert DIGIT_PALETTE_DEFAULTS["classic"] == ('#0000ff', '#008000', '#ff0000', '#000080', '#800000', '#008080', '#000000', '#808080')
    assert DIGIT_PALETTE_DEFAULTS["windows7"] == (
        "#4356a0", "#24651b", "#b02020", "#000080",
        "#800000", "#008080", "#000000", "#808080",
    )
    assert DIGIT_PALETTE_DEFAULTS["microsoft"] == ('#009db8', '#698323', '#b82759', '#2858a9', '#9e352b', '#007e80', '#303030', '#777777')
    assert DIGIT_PALETTE_DEFAULTS["google"] == ('#1976d2', '#388e3c', '#d32f2f', '#7b1fa2', '#ff8f00', '#00838f', '#424242', '#616161')
    assert DIGIT_PALETTE_DEFAULTS["flat"] == ("#245bb5", "#287d3c", "#c43131", "#59419b", "#98461e", "#187b81", "#252525", "#626262")
    assert DIGIT_PALETTE_DEFAULTS["rounded"] == ("#4275b8", "#45945c", "#d95555", "#8060ad", "#c17c38", "#32949b", "#40566b", "#788898")
