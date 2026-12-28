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
    cells, markers = cells
    assert cells.shape == shape and cells.dtype == np.int8
    assert np.array_equal(cells, generate_visual_board(*shape, style=style, seed=314).cells)
    count = 16 if style == 'windows7' else 15
    assert np.all(cells[markers] == CellState.HIDDEN)
    assert set(cells.flat) <= set(range(count))


@pytest.mark.parametrize('style,count', [('classic', 15), ('windows7', 16)])
def test_independent_sampling_and_uniform_aggregate(style, count):
    boards = [generate_visual_board(6, 7, style=style, seed=seed) for seed in range(1000)]
    assert any(board.starting_markers.sum() > 1 for board in boards)
    boards = [np.where(board.starting_markers, count, board.cells) for board in boards]
    count += 1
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
    assert metadata['starting_markers'] == cells.starting_markers.tolist()
    cells = cells.cells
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


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('palette', [None, {'covered': '#111111', 'revealed': '#eeeeee',
                                            'starting_marker': '#66ff88'}])
@pytest.mark.usefixtures('prepared_fonts')
def test_manual_starting_markers_render_as_covered_crosses(style, palette):
    game = generate_game(rows=1, columns=3, mine_count=0)
    game['starting_markers'][:] = False
    plain, before = render_board(game, style=style, cell_size=24, palette_override=palette)
    game['starting_markers'][0, :2] = True
    image, after = render_board(game, style=style, cell_size=24, palette_override=palette)
    assert before['cell_states'] == after['cell_states'] == [[9, 9, 9]]
    assert after['opened_surfaces'] == [[False, False, False]]
    assert after['starting_markers'] == [[True, True, False]]
    changed = np.any(np.asarray(image) != np.asarray(plain), axis=2)
    assert changed[12, 12] and not changed[0, 0]
    assert changed[7, 7] and changed[7, 16] and changed[16, 7] and changed[16, 16]
    assert not changed[7, 12] and not changed[12, 7]
    assert not changed[:, int(after['x_edges'][2]):].any()
    game['flags'][0, 0] = True
    with pytest.raises(ValueError, match="hidden"):
        render_board(game, style=style)
