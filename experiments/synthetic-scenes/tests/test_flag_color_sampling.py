"""Flag colors and transformations preserve geometry."""
import numpy as np
import pytest

from synthetic_scenes.minesweeper.palette import BoardPalette


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])

@pytest.mark.parametrize('design', [None, 'classic', 'triangular', 'rectangular', 'swallowtail', 'waving'])

@pytest.mark.usefixtures("prepared_fonts")

def test_renderer_uses_flag_roles_without_geometry_change(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG], [CellState.REVEALED_EMPTY, CellState.FLAG]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = primary
    roles = {'flag_fill': '#123456', 'flag_ink': '#654321'}
    actual = palette.model_copy(update=roles)
    options = {'style': style, 'visible_cells': cells, 'flag_design': design}
    baseline, old = render_board(game, palette_override=palette, **options)
    image, new = render_board(game, palette_override=actual, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert new[key] == old[key]
    assert new['style_parameters']['effective_palette']['symbol_overrides'].items() >= roles.items()

@pytest.mark.parametrize('elevated', [False, True])

@pytest.mark.parametrize('style', ['microsoft', 'windows7'])

@pytest.mark.usefixtures("prepared_fonts")

def test_flag_transforms_and_surface_options_preserve_geometry(style, elevated):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=3, mine_count=0, seed=5)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG, CellState.REVEALED_EMPTY]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = primary
    roles = {'flag_fill': '#123456', 'flag_ink': '#654321'}
    options = dict(style=style, visible_cells=cells, flag_design='waving',
                   flag_sx=.85, flag_sy=.9, flag_dx=.05, flag_dy=-.03, flag_rotation=10,
                   microsoft_elevation=elevated, windows7_lighting_style='radial')
    baseline, original = render_board(game, palette_override=palette, **options)
    image, result = render_board(game, palette_override=palette.model_copy(update=roles), **options)
    assert image.size == baseline.size
    assert all(result[key] == original[key] for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states'))


def test_microsoft_resolved_flag_surface_includes_tint():
    from synthetic_scenes.minesweeper.drawing import mix
    from synthetic_scenes.minesweeper.styles.microsoft import FLAG_TINT_COLOR, FLAG_TINT_MIX, resolve_palette

    primary = BoardPalette(covered='#303030', revealed='#eeeeee')
    assert resolve_palette(primary)['flag_center'] == mix(primary.covered, FLAG_TINT_COLOR, FLAG_TINT_MIX)
