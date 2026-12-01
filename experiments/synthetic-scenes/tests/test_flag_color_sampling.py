"""Flag rendering and transformation compatibility."""
from random import Random
import numpy as np
import pytest
from synthetic_scenes.minesweeper.flag_color_sampling import sample_flag_colors
from synthetic_scenes.minesweeper.palette import BoardPalette


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', [None, 'classic', 'triangular', 'rectangular', 'swallowtail', 'waving', 'outline'])
def test_renderer_uses_sampled_flag_roles_without_geometry_change(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import flagged_surface_spans
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG], [CellState.REVEALED_EMPTY, CellState.FLAG]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = flagged_surface_spans(style, palette)
    from synthetic_scenes.minesweeper.flag_color_sampling import flagged_surface_color
    from synthetic_scenes.minesweeper.renderer import STYLES
    resolved = STYLES[style].resolve_palette(palette) if style == 'microsoft' else None
    background = flagged_surface_color(style, palette.covered, resolved_palette=resolved)
    roles = sample_flag_colors(background, Random(12), design=design)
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
def test_flag_transforms_and_surface_options_preserve_geometry(style, elevated):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import flagged_surface_spans
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=3, mine_count=0, seed=5)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG, CellState.REVEALED_EMPTY]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = flagged_surface_spans(style, palette)
    from synthetic_scenes.minesweeper.flag_color_sampling import flagged_surface_color
    from synthetic_scenes.minesweeper.renderer import STYLES
    resolved = STYLES[style].resolve_palette(palette) if style == 'microsoft' else None
    background = flagged_surface_color(style, palette.covered, resolved_palette=resolved)
    roles = sample_flag_colors(background, Random(9), design='waving')
    options = dict(style=style, visible_cells=cells, flag_design='waving',
                   flag_sx=.85, flag_sy=.9, flag_dx=.05, flag_dy=-.03, flag_rotation=10,
                   microsoft_elevation=elevated, windows7_lighting_style='radial')
    baseline, original = render_board(game, palette_override=palette, **options)
    image, result = render_board(game, palette_override=palette.model_copy(update=roles), **options)
    assert image.size == baseline.size
    assert all(result[key] == original[key] for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states'))
