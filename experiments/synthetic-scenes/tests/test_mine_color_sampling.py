"""Mine renderer color helpers and geometry."""
import pytest

from synthetic_scenes.minesweeper.colors import contrast_ratio, mix_rgb
from synthetic_scenes.minesweeper.mine_colors import MINE_DECORATIVE_MIX, shaded_mine_colors, flower_petal_edge

MINE_DESIGNS = ('classic', 'circle', 'shaded', 'flower', 'cartoon_bomb')


def test_decorative_and_structural_derivations():
    assert shaded_mine_colors(None) == ('#65717e', ('#c9d5df', '#8998a8', '#475564', '#252f3a'))
    assert shaded_mine_colors('#8998a8') == shaded_mine_colors(None)
    assert shaded_mine_colors('#808080')[1][1] == '#808080'
    assert flower_petal_edge('#808080') == '#646464'
    assert contrast_ratio('#000000', '#ffffff') == 21

def test_circle_legacy_and_independent_glints(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    calls = []
    monkeypatch.setattr(symbols, 'circle', lambda *args: calls.append(args[-1]))
    symbols._google_mine(None, 0, 0, 32, '#808080', independent=True)
    assert calls == ['#808080', mix_rgb('#808080', '#ffffff', MINE_DECORATIVE_MIX)]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, '#808080')
    assert calls == ['#808080', mix_rgb('#808080', '#ffffff', .25)]
    calls.clear()
    symbols._google_mine(None, 0, 0, 32, None, independent=True)
    assert calls == ['#414141', '#777777']

@pytest.mark.parametrize('body', ['#202020', '#808080', '#eeeeee', '#ffffff'])

def test_circle_glint_mixes_toward_white(body, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    from synthetic_scenes.minesweeper.drawing import mix

    calls = []
    monkeypatch.setattr(symbols, 'circle', lambda *args: calls.append(args[-1]))
    monkeypatch.setattr(symbols, 'polygon', lambda *args: None)

    class Canvas:
        def drawCircle(self, *args):
            pass

    symbols._google_mine(Canvas(), 0, 0, 32, body, independent=True)
    assert calls[-1] == mix(body, '#ffffff', 0.40)

@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])

@pytest.mark.parametrize('design', MINE_DESIGNS)

@pytest.mark.usefixtures("prepared_fonts")

def test_mine_renderer_preserves_geometry_and_default(style, design):
    pytest.importorskip('skia')
    import numpy as np
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.REVEALED_EMPTY]])
    options = dict(style=style, mine_design=design, visible_cells=cells, mine_sx=.9,
                   mine_rotation=10, microsoft_elevation=style == 'microsoft')
    baseline, old = render_board(game, **options)
    default, default_metadata = render_board(game, palette_override=None, **options)
    assert default.tobytes() == baseline.tobytes() and default_metadata == old
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#224466')
    image, new = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert new[key] == old[key]
    assert new['style_parameters']['effective_palette']['symbol_overrides']['mine_body'] == '#224466'
