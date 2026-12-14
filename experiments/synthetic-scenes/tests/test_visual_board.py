"""Visual-only board generation and shared grid rendering."""
from collections import Counter

import numpy as np
import pytest

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.renderer import render_board, render_visual_board
from synthetic_scenes.minesweeper.visual_board import generate_visual_board


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('shape', [(1, 1), (2, 7), (7, 9), (40, 60)])
def test_random_visual_states(style, shape):
    cells = generate_visual_board(*shape, style=style, seed=314)
    assert cells.shape == shape and cells.dtype == np.int8
    assert np.array_equal(cells, generate_visual_board(*shape, style=style, seed=314))
    count = 16 if style == 'windows7' else 15
    assert set(cells.flat) <= set(range(count))


@pytest.mark.parametrize('style,count', [('classic', 15), ('windows7', 16)])
def test_independent_sampling_and_uniform_aggregate(style, count):
    boards = [generate_visual_board(6, 7, style=style, seed=seed) for seed in range(1000)]
    assert not np.array_equal(boards[0], boards[1])
    # Quotas would constrain every class to two or three per 42-cell board.
    assert any(max(Counter(board.flat).values()) >= 5 for board in boards)
    assert any(len(set(board.flat)) < count for board in boards)
    frequencies = np.bincount(np.concatenate([board.ravel() for board in boards]), minlength=count)
    assert len(frequencies) == count
    assert np.all(np.abs(frequencies / frequencies.sum() - 1 / count) < .005)


@pytest.mark.parametrize('rows,columns,style', [(0, 1, 'classic'), (1, -1, 'classic'),
                                                (True, 2, 'classic'), (2, 2, 'unknown')])
def test_invalid_generation_input(rows, columns, style):
    with pytest.raises(ValueError):
        generate_visual_board(rows, columns, style=style, seed=0)


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures('prepared_fonts')
def test_visual_grid_rendering_states_and_geometry(style):
    cells = generate_visual_board(4, 5, style=style, seed=4)
    image, metadata = render_visual_board(cells, style=style, cell_size=18, zoom=1.25,
                                         flag_scale=.8, mine_rotation=30)
    assert metadata['cell_states'] == cells.tolist()
    opened = ~np.isin(cells, (CellState.HIDDEN, CellState.FLAG, CellState.QUESTION_MARK))
    assert metadata['opened_surfaces'] == opened.tolist()
    assert metadata['rows'] == 4 and metadata['columns'] == 5
    assert metadata['boxes']['grid'] == (0, 0, *image.size)
    assert len(metadata['x_edges']) == 6 and len(metadata['y_edges']) == 5
    assert all(key not in metadata for key in ('status', 'generation_mode', 'board_seed', 'target_number'))
    assert metadata['style_parameters']['flag_scale'] == .8
    assert metadata['style_parameters']['mine_rotation'] == 30


@pytest.mark.usefixtures('prepared_fonts')
def test_windows7_flag_on_mine_matches_existing_gameplay_render():
    game = generate_game(rows=9, columns=9, mine_count=10, status='lost', progress=.5, seed=42)
    game['flags'][:] = game['board'] == -1
    game['flags'][game['triggered_mine']] = False
    image, metadata = render_board(game, style='windows7')
    cells = np.array(metadata['cell_states'], dtype=np.int8)
    assert np.any(cells == CellState.FLAG_ON_MINE)
    visual, result = render_visual_board(cells, style='windows7')
    assert visual.tobytes() == image.tobytes()
    assert result['cell_states'] == metadata['cell_states']
    assert result['opened_surfaces'] == metadata['opened_surfaces']


@pytest.mark.parametrize('cells,style', [([], 'classic'), ([[16]], 'windows7'), ([[-1]], 'classic'),
                                        ([[1.0]], 'classic'), ([[True]], 'classic'),
                                        ([[15]], 'classic')])
def test_invalid_visual_cells(cells, style):
    with pytest.raises(ValueError, match='visual cell states'):
        render_visual_board(cells, style=style)
