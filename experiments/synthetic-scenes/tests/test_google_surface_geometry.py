"""Joined Google boundaries remain inside the selected surface state."""
import itertools

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.renderer import render_board
from synthetic_scenes.minesweeper.styles.google import boundary_rectangles
from synthetic_scenes.render import render_scene
from synthetic_scenes.schema import GameAppearance


PALETTE = {'covered': '#a0a0a0', 'revealed': '#eeeeee'}


def render_mask(mask, mode='revealed', ratio=.125, **options):
    mask = np.asarray(mask, dtype=bool)
    rows, columns = mask.shape
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=rows, columns=columns, mine_count=0, status='new', seed=42)
    cells = np.where(mask, CellState.REVEALED_EMPTY, CellState.HIDDEN)
    return render_board(game, style='google', cell_size=16, visible_cells=cells,
                        boundary_ratio=ratio, google_boundary_mode=mode,
                        palette_override=PALETTE, **options)


@pytest.mark.parametrize('mode', ['none', 'revealed', 'covered'])
def test_schema_accepts_modes(mode):
    assert GameAppearance(style='google', google_boundary_mode=mode).google_boundary_mode == mode


def test_invalid_mode_is_rejected():
    with pytest.raises(ValidationError):
        GameAppearance(google_boundary_mode='outside')
    with pytest.raises(ValueError):
        render_board(generate_game(), google_boundary_mode='outside')


@pytest.mark.usefixtures("prepared_fonts")
def test_default_is_revealed_side_and_none_or_zero_disables():
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=1, columns=2, mine_count=0)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    default, meta = render_board(game, style='google', cell_size=16, visible_cells=cells, palette_override=PALETTE)
    explicit, explicit_meta = render_board(game, style='google', cell_size=16, visible_cells=cells,
                                            palette_override=PALETTE, google_boundary_mode='revealed')
    assert default.tobytes() == explicit.tobytes() and meta == explicit_meta
    disabled, disabled_meta = render_board(game, style='google', cell_size=16, visible_cells=cells,
                                            palette_override=PALETTE, google_boundary_mode='none')
    zero, zero_meta = render_board(game, style='google', cell_size=16, visible_cells=cells,
                                    palette_override=PALETTE, boundary_ratio=0)
    assert disabled.tobytes() == zero.tobytes()
    assert meta['cell_boxes'] == disabled_meta['cell_boxes'] == zero_meta['cell_boxes']
    assert tuple(np.asarray(default)[8, 16, :3]) != tuple(np.asarray(disabled)[8, 16, :3])
    assert tuple(np.asarray(default)[8, 15, :3]) == tuple(np.asarray(disabled)[8, 15, :3])


@pytest.mark.parametrize('mode', ['revealed', 'covered'])
@pytest.mark.parametrize('mask', [
    [[0, 0, 1], [0, 0, 1], [0, 0, 1]],  # straight, including board edges
    [[1, 1, 1], [1, 0, 1], [1, 1, 1]],  # isolated covered, concave joins
    [[0, 0, 0], [0, 1, 0], [0, 0, 0]],  # isolated revealed
    [[0, 1], [1, 0]],  # diagonal contacts
    [[0, 1, 0], [0, 1, 0], [0, 1, 0]],  # narrow region
    [[1, 0, 0], [1, 1, 0], [1, 1, 1]],  # turns at both edges
    [[0, 0], [0, 0]], [[1, 1], [1, 1]],
])
@pytest.mark.usefixtures("prepared_fonts")
def test_boundaries_stay_on_selected_cells_and_leave_annotations_unchanged(mask, mode):
    baseline, reference = render_mask(mask, mode='none')
    image, result = render_mask(mask, mode=mode)
    assert image.size == baseline.size and result == reference
    changed = np.any(np.asarray(image) != np.asarray(baseline), axis=2)
    selected = np.asarray(mask, dtype=bool) == (mode == 'revealed')
    allowed = np.repeat(np.repeat(selected, 16, axis=0), 16, axis=1)
    assert not changed[~allowed].any()
    if np.all(selected) or not np.any(selected):
        assert not changed.any()
    else:
        assert changed.any()


@pytest.mark.usefixtures("prepared_fonts")
def test_concave_join_fills_diagonal_corner_without_orthogonal_interface():
    opened = np.array([[False, True], [True, True]])
    assert boundary_rectangles(opened, 1, 1, 16, .125) == [(0, 0, 2, 2)]
    image, _ = render_mask(opened, mode='revealed')
    from synthetic_scenes.minesweeper.styles.google import resolve_palette
    from synthetic_scenes.minesweeper.palette import BoardPalette
    expected = resolve_palette(BoardPalette(**PALETTE))['boundary']
    assert tuple(np.asarray(image)[16, 16, :3]) == tuple(bytes.fromhex(expected[1:]))


def test_convex_and_diagonal_contacts_do_not_add_unrelated_squares():
    isolated = np.array([[False, False, False], [False, True, False], [False, False, False]])
    assert boundary_rectangles(isolated, 1, 1, 16, .125) == [
        (0, 0, 16, 2), (0, 14, 16, 2), (0, 0, 2, 16), (14, 0, 2, 16),
    ]
    diagonal = np.array([[True, False], [False, True]])
    assert boundary_rectangles(diagonal, 0, 0, 16, .125) == [(0, 14, 16, 2), (14, 0, 2, 16)]


@pytest.mark.parametrize('values', tuple(itertools.product((False, True), repeat=4)))
def test_all_two_by_two_vertex_configurations_join_without_protrusions(values):
    mask = np.asarray(values).reshape(2, 2)
    for row in range(2):
        for col in range(2):
            pieces = boundary_rectangles(mask, row, col, 16, .125)
            # Probe the center of the corner square adjacent to the shared vertex.
            x, y = (15 if col == 0 else 1), (15 if row == 0 else 1)
            painted = any(px <= x < px+w and py <= y < py+h for px, py, w, h in pieces)
            other_states = (mask[1-row, col], mask[row, 1-col], mask[1-row, 1-col])
            assert painted == any(state != mask[row, col] for state in other_states)


@pytest.mark.parametrize('size,ratio', [(8, .03), (13, .08), (32, .18)])
def test_fractional_boundary_width_without_minimum(size, ratio):
    opened = np.array([[False, True]])
    assert boundary_rectangles(opened, 0, 1, size, ratio) == [(0, 0, size*ratio, size)]
    assert boundary_rectangles(opened, 0, 0, size, ratio) == [(size-size*ratio, 0, size*ratio, size)]
    assert boundary_rectangles(opened, 0, 1, size, 0) == []


@pytest.mark.usefixtures("prepared_fonts")
def test_symbols_and_custom_transforms_preserve_annotations():
    game = generate_game(gameplay_options={"starting_marker_probability": 0}, rows=2, columns=3, mine_count=1, status='new', seed=42)
    cells = np.array([[CellState.FLAG, CellState.ONE, CellState.MINE],
                      [CellState.HIDDEN, CellState.TWO, CellState.QUESTION_MARK]])
    options = dict(style='google', visible_cells=cells, flag_design='classic', mine_design='classic',
                   font_sx=.9, flag_rotation=7., mine_rotation=5.)
    baseline, reference = render_board(game, google_boundary_mode='none', **options)
    image, result = render_board(game, google_boundary_mode='covered', **options)
    assert image.size == baseline.size and result == reference
    assert image.tobytes() != baseline.tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_uses_scene_details():
    appearance = {'style': 'google', 'google_boundary_mode': 'covered', 'boundary_ratio': .18}
    content = {'rows': 4, 'columns': 5, 'mine_count': 3, 'status': 'active',
               'progress': .4, 'seed': 42, 'appearance': appearance}
    request = {'mode': 'grid', 'seed': 42, 'windows': [{'type': 'minesweeper', 'content': content}]}
    _, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    assert resolved['windows'][0]['content']['appearance'] == appearance
    assert annotations['boards'][0]['style_parameters']['boundary_ratio'] == .18
    assert annotations['boards'][0]['style_parameters']['gap'] == 0


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_ignore_google_mode(style):
    game = generate_game(status='active', progress=.4, seed=42)
    original, reference = render_board(game, style=style)
    image, metadata = render_board(game, style=style, google_boundary_mode='none')
    assert image.tobytes() == original.tobytes() and metadata == reference
