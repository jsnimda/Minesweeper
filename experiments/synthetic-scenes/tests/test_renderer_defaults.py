"""Shared defaults remain aligned across validation, measurement and drawing."""
from inspect import signature

import pytest

from synthetic_scenes.schema import GameAppearance
from synthetic_scenes.minesweeper import defaults
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.game_region import render_game_region
from synthetic_scenes.minesweeper.geometry import cell_gap, measure_game_region, measure_grid, region_layout
from synthetic_scenes.minesweeper.renderer import render_board
from synthetic_scenes.minesweeper.regions import classic, microsoft, rounded, windows7
from synthetic_scenes.minesweeper.styles import classic as classic_style, flat, rounded as rounded_style, windows7 as windows7_style


def test_schema_and_renderer_share_appearance_defaults():
    parameters = signature(render_board).parameters
    for name in (
        'region_padding_scale', 'boundary_ratio', 'google_boundary_mode',
        'classic_bevel_ratio', 'classic_border_ratio', 'classic_border_orientation',
        'windows7_covered_shadow', 'windows7_lighting_style', 'microsoft_gap_ratio',
        'microsoft_elevation', 'microsoft_elevation_ratio', 'flat_border_ratio',
        'rounded_gap_ratio', 'rounded_radius_ratio',
    ):
        assert GameAppearance.model_fields[name].default == parameters[name].default == getattr(defaults, name.upper())


def test_geometry_and_style_signatures_share_defaults():
    for function in (cell_gap, measure_grid, measure_game_region):
        parameters = signature(function).parameters
        assert parameters['microsoft_gap_ratio'].default == defaults.MICROSOFT_GAP_RATIO
        assert parameters['rounded_gap_ratio'].default == defaults.ROUNDED_GAP_RATIO
    for function in (region_layout, measure_game_region, render_game_region,
                     classic.layout, microsoft.layout, rounded.layout, windows7.layout):
        assert signature(function).parameters['region_padding_scale'].default == defaults.REGION_PADDING_SCALE
    for function, field, expected in (
        (classic_style.draw_surface, 'bevel_ratio', defaults.CLASSIC_BEVEL_RATIO),
        (classic_style.draw_surface, 'border_ratio', defaults.CLASSIC_BORDER_RATIO),
        (classic_style.draw_surface, 'border_orientation', defaults.CLASSIC_BORDER_ORIENTATION),
        (flat.draw_surface, 'border_ratio', defaults.FLAT_BORDER_RATIO),
        (rounded_style.draw_surface, 'radius_ratio', defaults.ROUNDED_RADIUS_RATIO),
        (windows7_style.draw_surface, 'covered_shadow', defaults.WINDOWS7_COVERED_SHADOW),
        (windows7_style.draw_surface, 'lighting_style', defaults.WINDOWS7_LIGHTING_STYLE),
    ):
        assert signature(function).parameters[field].default == expected


@pytest.mark.parametrize('style', ['microsoft', 'rounded'])
@pytest.mark.parametrize('overrides', [{}, {'microsoft_gap_ratio': .3, 'rounded_gap_ratio': .25,
                                           'region_padding_scale': 1.5}])
@pytest.mark.usefixtures('prepared_fonts')
def test_gap_and_padding_defaults_and_overrides_match_rendering(style, overrides):
    game = generate_game(rows=4, columns=5, mine_count=3, status='new', seed=4)
    appearance = GameAppearance(style=style, **overrides)
    gap_options = {name: getattr(appearance, name) for name in ('microsoft_gap_ratio', 'rounded_gap_ratio')}
    grid, metadata = render_board(game, style=style, **overrides)
    region, _ = render_game_region(game, style=style, **overrides)
    assert grid.size == measure_grid(4, 5, style, **gap_options)
    assert metadata['style_parameters']['gap'] == cell_gap(style, 32, **gap_options)
    assert region.size == measure_game_region(4, 5, style, remaining=3,
                                               region_padding_scale=appearance.region_padding_scale,
                                               **gap_options)


def test_general_and_transform_defaults_match_schema_and_renderer():
    parameters = signature(render_board).parameters
    for name in ("style", "theme", "cell_size", "zoom", "mine_variant",
                 "font_sx", "font_sy", "font_dx", "font_dy"):
        assert GameAppearance.model_fields[name].default == parameters[name].default == getattr(defaults, name.upper())
    for symbol in ("flag", "mine"):
        for transform in ("scale", "sx", "sy", "flip", "rotation", "dx", "dy"):
            name = f"{symbol}_{transform}"
            assert GameAppearance.model_fields[name].default == parameters[name].default == getattr(defaults, f"{symbol.upper()}_{transform.upper()}")


def test_native_default_tables_remain_available_to_existing_consumers():
    from synthetic_scenes.minesweeper import digit_palettes, flag_palettes, game_state_colors, native_fonts

    assert native_fonts.NATIVE_FONT_DEFAULTS is defaults.NATIVE_FONT_DEFAULTS
    assert digit_palettes.STYLE_PALETTES is defaults.STYLE_PALETTES
    assert flag_palettes.MICROSOFT_FLAG is defaults.MICROSOFT_FLAG
    assert game_state_colors.EXPLODED_FILL == defaults.EXPLODED_FILL
    assert defaults.NATIVE_FLAG_DESIGNS["microsoft"] == "triangular"
    assert defaults.MICROSOFT_NATIVE_FLAG_BASE != defaults.MODERN_FLAG_BASE
    assert defaults.NATIVE_MINE_DESIGNS["windows7"] == "shaded"


def test_native_palettes_and_mine_references_are_shared():
    from synthetic_scenes.minesweeper.mine_colors import shaded_mine_colors
    from synthetic_scenes.minesweeper.styles import google, microsoft

    for module, name in ((classic_style, "CLASSIC_THEMES"), (flat, "FLAT_THEMES"),
                         (google, "GOOGLE_THEMES"), (microsoft, "MICROSOFT_THEMES"),
                         (rounded_style, "ROUNDED_THEMES"), (windows7_style, "WINDOWS7_THEMES")):
        assert module.THEMES is getattr(defaults, name)
    assert defaults.WINDOWS7_THEMES["blue"] is defaults.WINDOWS7_THEMES["default"]
    assert defaults.METAL_MINE_BODY == "#a0a8ae"
    assert shaded_mine_colors(None)[1][1] == defaults.SHADED_MINE_REFERENCE_BODY == "#8998a8"


def test_region_layouts_share_zoom_default():
    from synthetic_scenes.minesweeper.regions import flat as flat_region, google as google_region

    for module in (classic, flat_region, google_region, microsoft, rounded, windows7):
        assert signature(module.layout).parameters["zoom"].default == defaults.ZOOM
