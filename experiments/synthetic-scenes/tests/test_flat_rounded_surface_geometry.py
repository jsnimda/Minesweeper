"""Flat border and Rounded geometry preserve board and scene contracts."""
import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid, region_layout
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes.minesweeper.styles import flat, rounded
from synthetic_scenes.render import render_scene
from synthetic_scenes.schema import GameAppearance


def fixture(rows=2, columns=3):
    game = generate_game(rows=rows, columns=columns, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG, CellState.REVEALED_EMPTY],
                      [CellState.ONE, CellState.QUESTION_MARK, CellState.MINE]])
    return game, cells


@pytest.mark.usefixtures("prepared_fonts")
def test_flat_default_matches_previous_operations(monkeypatch):
    game, cells = fixture()
    image, reference = render_board(game, style='flat', cell_size=13, visible_cells=cells)
    def legacy(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None, **options):
        covered, revealed, edge = flat.THEMES[theme]
        face = revealed if opened else covered
        half = s * .025 / 2
        flat.rect(canvas, x, y, s, s, edge)
        flat.rect(canvas, x+half, y+half, s-2*half, s-2*half, face)
    monkeypatch.setattr(flat, 'draw_surface', legacy)
    previous, result = render_board(game, style='flat', cell_size=13, visible_cells=cells)
    assert previous.tobytes() == image.tobytes() and result == reference


@pytest.mark.parametrize('size,ratio', [(8, .01), (13, .025), (32, .08)])
def test_flat_border_uses_fractional_half_width_on_both_surface_types(monkeypatch, size, ratio):
    rectangles = []
    monkeypatch.setattr(flat, 'rect', lambda canvas, x, y, w, h, color: rectangles.append((x, y, w, h)))
    half = size * ratio / 2
    for opened in (False, True):
        rectangles.clear()
        flat.draw_surface(None, 0, 0, size, opened, 0, 0, 'default', {}, border_ratio=ratio)
        assert rectangles[0] == (0, 0, size, size)
        assert rectangles[1] == pytest.approx((half, half, size-2*half, size-2*half))
        # Adjacent cells contribute one half each, yielding one full shared line.
        assert (size - (rectangles[1][0] + rectangles[1][2])) + half == pytest.approx(size*ratio)


@pytest.mark.parametrize('options', [
    {'flat_border_ratio': 0}, {'flat_border_ratio': -0.01}, {'flat_border_ratio': 1},
    {'flat_border_ratio': float('nan')}, {'rounded_gap_ratio': 0},
    {'rounded_gap_ratio': -0.01}, {'rounded_gap_ratio': 1.01},
    {'rounded_gap_ratio': float('inf')}, {'rounded_radius_ratio': 0},
    {'rounded_radius_ratio': -.01}, {'rounded_radius_ratio': .51},
    {'rounded_radius_ratio': float('nan')},
])
def test_invalid_geometry(options):
    with pytest.raises(ValidationError):
        GameAppearance(**options)
    with pytest.raises(ValueError):
        render_board(generate_game(), **options)


@pytest.mark.usefixtures("prepared_fonts")
def test_flat_variation_preserves_geometry_and_annotations():
    game, cells = fixture()
    image, reference = render_board(game, style='flat', visible_cells=cells)
    changed, result = render_board(game, style='flat', visible_cells=cells, flat_border_ratio=.08)
    assert image.size == changed.size == (96, 64)
    assert result == reference and image.tobytes() != changed.tobytes()
    assert result['style_parameters']['gap'] == 0 and result['style_parameters']['pitch'] == 32


@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_default_matches_previous_operations(monkeypatch):
    game, cells = fixture()
    image, reference = render_board(game, style='rounded', cell_size=13, visible_cells=cells)
    def legacy(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None, **options):
        covered, revealed, _ = rounded.THEMES[theme]
        rounded.rounded_rect(canvas, x, y, s, s, s*.12, revealed if opened else covered)
    monkeypatch.setattr(rounded, 'draw_surface', legacy)
    previous, result = render_board(game, style='rounded', cell_size=13, visible_cells=cells)
    assert previous.tobytes() == image.tobytes() and result == reference


def test_rounded_gap_ratio_is_independent_of_microsoft_gap_ratio():
    from synthetic_scenes.minesweeper.geometry import cell_gap

    assert cell_gap("rounded", 32, rounded_gap_ratio=.25, microsoft_gap_ratio=.09) == 8
    assert cell_gap("rounded", 32, rounded_gap_ratio=.25, microsoft_gap_ratio=.2) == 8
    assert cell_gap("microsoft", 32, rounded_gap_ratio=.25, microsoft_gap_ratio=.2) == 6


@pytest.mark.parametrize('size,ratio', [(8, .04), (13, .12), (32, .25)])
@pytest.mark.parametrize('opened', [False, True])
def test_rounded_fractional_radius(monkeypatch, size, ratio, opened):
    calls = []
    monkeypatch.setattr(rounded, 'rounded_rect', lambda canvas, x, y, w, h, radius, color:
                        calls.append((x, y, w, h, radius)))
    rounded.draw_surface(None, 0, 0, size, opened, 0, 0, 'default', {}, radius_ratio=ratio)
    assert calls == [(0, 0, size, size, size*ratio)]


@pytest.mark.parametrize('gap_ratio', [.03, .08, .20])
@pytest.mark.parametrize('size,zoom', [(8, 1.), (17, 1.25), (32, 1.)])
@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_gap_geometry_and_panel(gap_ratio, size, zoom):
    game, cells = fixture()
    effective = max(8, round(size*zoom))
    gap = max(1, round(effective*gap_ratio))
    pitch = effective + gap
    expected = (3*effective+2*gap, 2*effective+gap)
    image, meta = render_board(game, style='rounded', cell_size=size, zoom=zoom,
                               rounded_gap_ratio=gap_ratio, visible_cells=cells)
    assert image.size == expected
    assert measure_grid(2, 3, 'rounded', size, zoom, rounded_gap_ratio=gap_ratio) == expected
    assert meta['style_parameters']['gap'] == gap and meta['style_parameters']['pitch'] == pitch
    assert meta['cell_boxes'][1][1] == (pitch, pitch, pitch+effective, pitch+effective)
    assert meta['x_edges'] == [0., pitch-gap/2, 2*pitch-gap/2, expected[0]]
    assert meta['y_edges'] == [0., pitch-gap/2, expected[1]]
    panel, panel_meta = render_game_region(game, style='rounded', cell_size=size, zoom=zoom,
                                           rounded_gap_ratio=gap_ratio, visible_cells=cells)
    layout = region_layout(expected, 'rounded', effective, zoom, tile_gap=gap)
    assert panel.size == layout['size'] == measure_game_region(2, 3, 'rounded', size, zoom,
                                                               rounded_gap_ratio=gap_ratio)
    gx, gy = panel_meta['grid_origin']
    assert panel.getpixel((gx + effective // 2, gy + effective // 2)) == image.getpixel((effective // 2, effective // 2))


@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_panel_uses_custom_pitch_for_counter_capacity():
    game = generate_game(rows=9, columns=9, mine_count=0, status='new', seed=42)
    image, meta = render_game_region(game, style='rounded', cell_size=8, rounded_gap_ratio=1.)
    layout = region_layout((136, 136), 'rounded', 8, tile_gap=8)
    assert image.size == layout['size']
    assert image.size == measure_game_region(9, 9, 'rounded', 8, rounded_gap_ratio=1.)
    assert meta['boxes']['grid'][2] - meta['boxes']['grid'][0] == 136
    assert meta['style_parameters']['gap'] == 8
    assert meta['boxes']['mine_counter'] == layout['mine_counter']
    assert meta['boxes']['timer'] == layout['timer']
    expanded = region_layout((136, 136), 'rounded', 8, tile_gap=8, remaining=-123456789)
    assert expanded['mine_counter'][2] - expanded['mine_counter'][0] > layout['mine_counter'][2] - layout['mine_counter'][0]
    assert expanded['mine_counter'][2] < expanded['timer'][0]


@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_radius_and_independent_content_preserve_annotations():
    game, cells = fixture()
    options = dict(style='rounded', visible_cells=cells, flag_design='classic', mine_design='classic',
                   font_sx=.9, flag_rotation=7., mine_rotation=5.)
    image, reference = render_board(game, **options)
    changed, result = render_board(game, rounded_radius_ratio=.25, **options)
    assert result == reference and image.size == changed.size
    assert image.tobytes() != changed.tobytes()


@pytest.mark.parametrize('mode', ['grid', 'game', 'desktop'])
@pytest.mark.parametrize('style,changes', [('flat', {'flat_border_ratio': .08}),
                                         ('rounded', {'rounded_gap_ratio': .2, 'rounded_radius_ratio': .25})])
@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_and_scaled_geometry(mode, style, changes):
    appearance = {'style': style, 'cell_size': 17, 'zoom': 1.25, **changes}
    content = {'rows': 4, 'columns': 5, 'mine_count': 2, 'status': 'active',
               'progress': .4, 'seed': 42, 'appearance': appearance}
    request = {'mode': mode, 'seed': 42, 'windows': [{'type': 'minesweeper', 'content': content}]}
    if mode == 'desktop':
        request.update(screen={'width': 1600, 'height': 1000, 'scale': 1.5},
                       desktop={'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
                       wallpaper={'category': 'procedural', 'seed': 42})
    _, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    assert resolved['windows'][0]['content']['appearance'] == appearance
    board = annotations['boards'][0]
    scale = 1.5 if mode == 'desktop' else 1.
    size = max(8, round(board['resolved_cell_size'] * 1.25 * scale))
    gap = max(1, round(size*.2)) if style == 'rounded' else 0
    assert board['style_parameters']['gap'] == gap
    assert board['style_parameters']['pitch'] == size+gap
    x, y, right, bottom = board['boxes']['grid']
    assert (right-x, bottom-y) == (5*size+4*gap, 4*size+3*gap)
    if mode == 'desktop':
        game = generate_game(rows=4, columns=5, mine_count=2, status="active", progress=.4, seed=42)
        remaining = int(np.count_nonzero(game["board"] == -1) - np.count_nonzero(game["flags"]))
        size_expected = measure_game_region(4, 5, style, board['resolved_cell_size'], 1.25*scale,
                                            remaining=remaining, rounded_gap_ratio=changes.get('rounded_gap_ratio', .08))
        from synthetic_scenes.desktop_rendering.generic_window import window_size
        x, y, right, bottom = board['window_box']
        assert (right-x, bottom-y) == window_size(size_expected, style='modern', scale=scale)
        assert board['boxes']['game_content'] == tuple((min if i < 2 else max)(board["boxes"][name][i] for name in ("grid", "mine_counter", "timer")) for i in range(4))


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google'])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_ignore_flat_and_rounded_options(style):
    game, cells = fixture()
    image, reference = render_board(game, style=style, visible_cells=cells, microsoft_gap_ratio=.2)
    changed, result = render_board(game, style=style, visible_cells=cells, microsoft_gap_ratio=.2,
                                   flat_border_ratio=.08, rounded_gap_ratio=.2, rounded_radius_ratio=.25)
    assert changed.tobytes() == image.tobytes() and result == reference


@pytest.mark.parametrize('palette,expected', [
    (None, (0xdc, 0xe2, 0xe8)),
    ({'covered': '#626262', 'revealed': '#2c2c2c'}, (0x21, 0x21, 0x21)),
    ({'covered': '#2c2c2c', 'revealed': '#626262'}, (0x21, 0x21, 0x21)),
])
@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_gap_pixels_use_context_background(palette, expected):
    game = generate_game(rows=1, columns=2, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    options = dict(style='rounded', cell_size=32, rounded_gap_ratio=.25,
                   visible_cells=cells, palette_override=palette)

    grid, metadata = render_board(game, **options)
    # The eight-pixel gap lies between x=32 and x=40, away from rounded corners.
    assert tuple(np.asarray(grid)[16, 36, :3]) == expected
    if palette is not None:
        assert metadata['style_parameters']['effective_palette']['surfaces']['gap_background'] == '#212121'

    region, region_metadata = render_game_region(game, **options)
    x, y = region_metadata['grid_origin']
    assert tuple(np.asarray(region)[y + 16, x + 36, :3]) == (0xdc, 0xe2, 0xe8)
    assert region.getpixel((x + 16, y + 16)) == grid.getpixel((16, 16))
