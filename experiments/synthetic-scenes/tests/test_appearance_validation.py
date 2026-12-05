"""Appearance validation agrees across public renderer entry points."""

import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid
from synthetic_scenes.minesweeper.renderer import render_board
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("options", [
    {"style": "invalid"},
    {"style": "flat", "theme": "blue"},
    {"classic_bevel_ratio": .5},
    {"microsoft_gap_ratio": -0.1},
    {"rounded_gap_ratio": 0},
    {"digit_palette": ("bad",) * 8},
    {"flag_design": "invalid"},
    {"flag_design": "classic", "flag_base": "rounded"},
    {"mine_design": "invalid"},
    {"mine_variant": "flower"},
    {"flag_scale": 0},
    {"mine_rotation": float("inf")},
])
def test_schema_and_board_reject_invalid_options_before_symbol_drawing(options):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=1)
    with pytest.raises(ValueError):
        GameAppearance.model_validate(options)
    with pytest.raises(ValueError):
        render_board(game, **options)


@pytest.mark.parametrize("options", [
    {"style": "invalid"},
    {"microsoft_gap_ratio": -0.1},
    {"rounded_gap_ratio": 0},
])
def test_measurement_and_board_reject_invalid_geometry(options):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=1)
    for measure in (measure_grid, measure_game_region):
        with pytest.raises(ValueError):
            measure(3, 3, **options)
    with pytest.raises(ValueError):
        render_board(game, **options)


def test_supported_themes_match_renderer_styles():
    from synthetic_scenes.minesweeper.renderer import STYLES
    from synthetic_scenes.minesweeper.validation import THEMES

    assert set(THEMES) == set(STYLES)
    for style, module in STYLES.items():
        assert set(THEMES[style]) == set(module.THEMES)


def test_explicit_none_theme_is_rejected():
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=1)
    with pytest.raises(ValueError):
        render_board(game, theme=None)
    with pytest.raises(ValueError):
        GameAppearance.model_validate({"theme": None})
