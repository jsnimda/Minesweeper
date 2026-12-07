"""Microsoft gap and elevation preserve grid and scene geometry."""
import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid, region_layout
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes.minesweeper.styles import microsoft
from synthetic_scenes.render import render_scene
from synthetic_scenes.schema import GameAppearance


def fixture():
    game = generate_game(rows=2, columns=3, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG, CellState.REVEALED_EMPTY],
                      [CellState.ONE, CellState.QUESTION_MARK, CellState.MINE]])
    return game, cells


@pytest.mark.usefixtures("prepared_fonts")
def test_default_compatibility(monkeypatch):
    import skia
    from synthetic_scenes.minesweeper.drawing import color

    game, cells = fixture()
    image, metadata = render_board(game, style="microsoft", visible_cells=cells, microsoft_elevation=False)
    def legacy_tile(canvas, x, y, s, center, edge, outline, **options):
        radius = s * .08
        outer = skia.Rect.MakeXYWH(x, y, s, s)
        canvas.drawRoundRect(outer, radius, radius, skia.Paint(Color=color(outline), AntiAlias=True))
        inset = max(.65, s * .035)
        inner = skia.Rect.MakeXYWH(x+inset, y+inset, s-2*inset, s-2*inset)
        paint = skia.Paint(AntiAlias=True)
        paint.setShader(skia.GradientShader.MakeRadial(
            skia.Point(x+s/2, y+s/2), s*.65,
            [color(center), color(center), color(edge)], [0., .42, 1.]))
        canvas.drawRoundRect(inner, max(0., radius-inset), max(0., radius-inset), paint)
    monkeypatch.setattr(microsoft, '_tile', legacy_tile)
    explicit, result = render_board(game, style='microsoft', visible_cells=cells,
                                    microsoft_gap_ratio=.05, microsoft_elevation=False,
                                    microsoft_elevation_ratio=.05)
    assert explicit.tobytes() == image.tobytes()
    assert result == metadata
    assert image.size == (100, 66)  # 32-pixel cells, 2-pixel gaps
    assert metadata['style_parameters']['gap'] == 2


@pytest.mark.usefixtures("prepared_fonts")
def test_default_elevation_matches_explicit_and_preserves_measurements():
    game, cells = fixture()
    default, metadata = render_board(game, style="microsoft", visible_cells=cells)
    explicit, explicit_metadata = render_board(game, style="microsoft", visible_cells=cells,
                                                microsoft_elevation=True)
    assert default.tobytes() == explicit.tobytes()
    assert metadata == explicit_metadata
    assert default.size == measure_grid(2, 3, "microsoft")
    panel, _ = render_game_region(game, style="microsoft", visible_cells=cells)
    assert panel.size == measure_game_region(2, 3, "microsoft")


@pytest.mark.usefixtures("prepared_fonts")
def test_panel_counter_uses_actual_custom_pitch():
    game = generate_game(rows=9, columns=9, mine_count=0, status='new', seed=42)
    image, metadata = render_game_region(game, style='microsoft', cell_size=8, microsoft_gap_ratio=1.)
    expected_grid = (136, 136)
    layout = region_layout(expected_grid, 'microsoft', 8, tile_gap=8)
    assert image.size == layout['size']
    assert metadata['boxes']['mine_counter'] == layout['mine_counter']
    assert metadata['boxes']['timer'] == layout['timer']


@pytest.mark.parametrize('ratio', [.03, .09, .20])
@pytest.mark.parametrize('size,zoom', [(8, 1.), (17, 1.25), (32, 1.)])
@pytest.mark.usefixtures("prepared_fonts")
def test_gap_geometry_and_panel(ratio, size, zoom):
    game, cells = fixture()
    effective = max(8, round(size * zoom))
    gap = max(1, round(effective * ratio))
    pitch = effective + gap
    expected = (3 * effective + 2 * gap, 2 * effective + gap)
    image, meta = render_board(game, style='microsoft', cell_size=size, zoom=zoom,
                               microsoft_gap_ratio=ratio, visible_cells=cells)
    assert image.size == expected
    assert measure_grid(2, 3, 'microsoft', size, zoom, microsoft_gap_ratio=ratio) == expected
    assert meta['style_parameters']['gap'] == gap
    assert meta['style_parameters']['pitch'] == pitch
    assert meta['cell_boxes'][1][1] == (pitch, pitch, pitch+effective, pitch+effective)
    assert meta['x_edges'] == [0., pitch-gap/2, 2*pitch-gap/2, expected[0]]
    assert meta['y_edges'] == [0., pitch-gap/2, expected[1]]
    panel, panel_meta = render_game_region(game, style='microsoft', cell_size=size, zoom=zoom,
                                           microsoft_gap_ratio=ratio, visible_cells=cells)
    assert panel.size == measure_game_region(2, 3, 'microsoft', size, zoom, microsoft_gap_ratio=ratio)
    layout = region_layout(expected, 'microsoft', effective, zoom, tile_gap=gap)
    assert panel.size == layout['size']
    gx, gy = layout['grid_origin']
    assert panel_meta['cell_boxes'][1][1] == (gx+pitch, gy+pitch, gx+pitch+effective, gy+pitch+effective)
    gx, gy = panel_meta['grid_origin']
    assert panel.getpixel((gx + effective // 2, gy + effective // 2)) == image.getpixel((effective // 2, effective // 2))


@pytest.mark.parametrize('options', [
    {'microsoft_gap_ratio': -.01}, {'microsoft_gap_ratio': 1.01}, {'microsoft_gap_ratio': float('nan')},
    {'microsoft_elevation': 1}, {'microsoft_elevation': 'yes'},
    {'microsoft_elevation_ratio': -.01}, {'microsoft_elevation_ratio': .5},
    {'microsoft_elevation_ratio': float('inf')},
])
def test_invalid_options(options):
    with pytest.raises(ValidationError):
        GameAppearance(**options)
    with pytest.raises(ValueError):
        render_board(generate_game(), **options)


@pytest.mark.parametrize('size,ratio', [(8, .025), (13, .05), (32, .08)])
def test_transform_aligns_covered_and_revealed_cells(size, ratio):
    from synthetic_scenes.minesweeper.renderer import _elevated_cell

    class Canvas:
        def __init__(self):
            self.operations = []
        def save(self):
            self.operations.append(('save',))
        def translate(self, x, y):
            self.operations.append(('translate', x, y))
        def scale(self, x, y):
            self.operations.append(('scale', x, y))
        def restore(self):
            self.operations.append(('restore',))

    for opened in (False, True):
        canvas = Canvas()
        with _elevated_cell(canvas, 7, 11, size, ratio, opened):
            canvas.operations.append(('draw',))
        assert canvas.operations == [
            ('save',), ('translate', 7, 11 + (size*ratio if opened else 0)),
            ('scale', 1.0, 1.0-ratio), ('translate', -7, -11), ('draw',), ('restore',),
        ]
        top = 11 + (size*ratio if opened else 0)
        bottom = top + size*(1-ratio)
        assert top == pytest.approx(11 + (size*ratio if opened else 0))
        assert bottom == pytest.approx(11+size if opened else 11+size*(1-ratio))


@pytest.mark.parametrize('flagged', [False, True])
def test_sidewall_is_limited_to_lower_strip_and_uses_existing_color(flagged):
    from synthetic_scenes.minesweeper.drawing import color, mix

    class Canvas:
        def __init__(self):
            self.clip = None
            self.colors = []
        def save(self):
            pass
        def restore(self):
            pass
        def clipRect(self, rect):
            self.clip = (rect.left(), rect.top(), rect.width(), rect.height())
        def drawRoundRect(self, rect, rx, ry, paint):
            self.colors.append(paint.getColor())

    canvas = Canvas()
    microsoft.draw_elevation_sidewall(canvas, 4, 6, 32, 'default', flagged, .05)
    inset = max(.65, 32*.035)
    sidewall_top = 6 + (32-2*inset)*(1-.05)
    face_bottom = 6 + (32-inset)*(1-.05)
    assert sidewall_top < face_bottom
    assert canvas.clip == pytest.approx((4, sidewall_top, 32, 6+32-sidewall_top))
    edge = '#dca82c' if flagged else microsoft.THEMES['default'][1]
    assert canvas.colors == [color(mix(edge, '#000000', .25))]


@pytest.mark.parametrize('opened,flagged', [(False, False), (False, True), (True, False)])
def test_elevated_outline_uses_unscaled_thickness_and_final_bounds(opened, flagged):
    import skia
    from synthetic_scenes.minesweeper.drawing import color

    class Canvas:
        def drawRoundRect(self, rect, rx, ry, paint):
            self.bounds = (rect.left(), rect.top(), rect.width(), rect.height())
            self.width = paint.getStrokeWidth()
            self.style = paint.getStyle()
            self.ink = paint.getColor()

    canvas = Canvas()
    size, ratio = 32, .08
    thickness = max(.65, size*.035)
    microsoft.draw_elevation_outline(canvas, 4, 6, size, opened, flagged, ratio)
    top = 6 + (size*ratio if opened else 0)
    height = size*(1-ratio) if opened else size
    assert canvas.bounds == pytest.approx((4+thickness/2, top+thickness/2,
                                           size-thickness, height-thickness))
    assert canvas.width == pytest.approx(thickness)
    assert canvas.style == skia.Paint.kStroke_Style
    assert canvas.ink == color('#59461b' if flagged else '#171b20')


@pytest.mark.usefixtures("prepared_fonts")
def test_surface_and_independent_content_share_cell_transform(monkeypatch):
    from synthetic_scenes.minesweeper import renderer
    game, cells = fixture()
    original_surface = microsoft.draw_surface
    original_content = renderer._draw_content
    transforms = {'surface': {}, 'content': {}}
    sidewalls = []
    outlines = []
    events = []
    original_sidewall = microsoft.draw_elevation_sidewall
    original_outline = microsoft.draw_elevation_outline

    def record_surface(canvas, x, y, s, opened, row, col, *args, **kwargs):
        events.append('surface')
        assert kwargs['draw_outline'] is False
        matrix = canvas.getTotalMatrix()
        transforms['surface'][(row, col)] = (matrix.getScaleY(), matrix.getTranslateY())
        return original_surface(canvas, x, y, s, opened, row, col, *args, **kwargs)

    def record_content(canvas, x, y, size, state, *args, **kwargs):
        events.append('content')
        matrix = canvas.getTotalMatrix()
        transforms['content'][(round(y/34), round(x/34))] = (matrix.getScaleY(), matrix.getTranslateY())
        return original_content(canvas, x, y, size, state, *args, **kwargs)

    def record_sidewall(canvas, x, y, s, theme, flagged, ratio, **kwargs):
        events.append('sidewall')
        sidewalls.append((x, y, flagged))
        return original_sidewall(canvas, x, y, s, theme, flagged, ratio, **kwargs)

    def record_outline(canvas, x, y, s, opened, flagged, ratio, **kwargs):
        events.append('outline')
        matrix = canvas.getTotalMatrix()
        outlines.append((x, y, opened, flagged, matrix.getScaleY(), matrix.getTranslateY()))
        return original_outline(canvas, x, y, s, opened, flagged, ratio, **kwargs)

    monkeypatch.setattr(microsoft, 'draw_surface', record_surface)
    monkeypatch.setattr(renderer, '_draw_content', record_content)
    monkeypatch.setattr(microsoft, 'draw_elevation_sidewall', record_sidewall)
    monkeypatch.setattr(microsoft, 'draw_elevation_outline', record_outline)
    _, meta = render_board(game, style='microsoft', cell_size=32, visible_cells=cells,
                           microsoft_elevation=True, microsoft_elevation_ratio=.08,
                           flag_design='classic', mine_design='classic', font_sx=.9)
    for row in range(2):
        for col in range(3):
            opened = meta['opened_surfaces'][row][col]
            expected_y = row*34*.08 + (32*.08 if opened else 0)
            expected = (.92, expected_y)
            assert transforms['surface'][(row, col)] == pytest.approx(expected)
            assert transforms['content'][(row, col)] == pytest.approx(expected)
    assert sidewalls == [(0, 0, False), (34, 0, True), (34, 34, False)]
    assert len(outlines) == 6
    assert all(scale == pytest.approx(1.) and offset == pytest.approx(0.)
               for _, _, _, _, scale, offset in outlines)
    assert events[-6:] == ['outline'] * 6


@pytest.mark.usefixtures("prepared_fonts")
def test_elevation_changes_covered_flagged_and_revealed_tiles():
    game, cells = fixture()
    baseline, reference = render_board(game, style="microsoft", visible_cells=cells, microsoft_elevation=False)
    raised, result = render_board(game, style='microsoft', visible_cells=cells,
                                  microsoft_elevation=True, microsoft_elevation_ratio=.08)
    assert result == reference and raised.size == baseline.size
    for row, col in ((0, 0), (0, 1), (1, 1), (0, 2), (1, 0), (1, 2)):
        box = result['cell_boxes'][row][col]
        assert baseline.crop(box).tobytes() != raised.crop(box).tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_revealed_exposed_upper_strip_is_board_background():
    game = generate_game(rows=1, columns=1, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.REVEALED_EMPTY]])
    image, _ = render_board(game, style='microsoft', visible_cells=cells,
                            cell_size=32, microsoft_elevation=True, microsoft_elevation_ratio=.25)
    assert np.all(np.asarray(image)[:7, :, :3] == np.array([0x30, 0x36, 0x3c]))


@pytest.mark.usefixtures("prepared_fonts")
def test_independent_content_uses_unchanged_positions(monkeypatch):
    from synthetic_scenes.minesweeper import renderer
    game, cells = fixture()
    original = renderer._draw_content
    calls = []
    def record(*args, **kwargs):
        calls.append((args[1], args[2], args[3], args[4]))
        return original(*args, **kwargs)
    monkeypatch.setattr(renderer, '_draw_content', record)
    options = dict(style='microsoft', visible_cells=cells, flag_design='classic',
                   mine_design='classic', font_sx=.9, microsoft_gap_ratio=.2)
    baseline, reference = render_board(game, microsoft_elevation=False, **options)
    baseline_calls = calls[:]
    calls.clear()
    raised, result = render_board(game, microsoft_elevation=True, **options)
    assert raised.size == baseline.size and result == reference
    assert calls == baseline_calls


@pytest.mark.parametrize('mode', ['grid', 'game', 'desktop'])
@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_and_scaling(mode):
    options = {'style': 'microsoft', 'cell_size': 17, 'zoom': 1.25,
               'microsoft_gap_ratio': .2, 'microsoft_elevation': True, 'microsoft_elevation_ratio': .08}
    content = {'rows': 4, 'columns': 5, 'mine_count': 2, 'status': 'active',
               'progress': .4, 'seed': 42, 'appearance': options}
    request = {'mode': mode, 'seed': 42, 'windows': [{'type': 'minesweeper', 'content': content}]}
    if mode == 'desktop':
        request.update(screen={'width': 1600, 'height': 1000, 'scale': 1.5},
                       desktop={'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
                       wallpaper={'category': 'procedural', 'seed': 42})
    _, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    assert resolved['windows'][0]['content']['appearance'] == options
    board = annotations['boards'][0]
    scale = 1.5 if mode == 'desktop' else 1.
    size = max(8, round(board['resolved_cell_size'] * 1.25 * scale))
    gap = max(1, round(size * .2))
    assert board['style_parameters']['gap'] == gap
    assert board['style_parameters']['pitch'] == size + gap
    x, y, right, bottom = board['boxes']['grid']
    assert (right-x, bottom-y) == (5*size+4*gap, 4*size+3*gap)
    if mode == 'desktop':
        expected = measure_game_region(4, 5, 'microsoft', board['resolved_cell_size'], 1.25*scale,
                                       microsoft_gap_ratio=.2)
        from synthetic_scenes.desktop_rendering.generic_window import window_size
        x, y, right, bottom = board['window_box']
        assert (right-x, bottom-y) == window_size(expected, style='modern', scale=scale)
        assert board['boxes']['game_content'] == tuple((min if i < 2 else max)(board["boxes"][name][i] for name in ("grid", "mine_counter", "timer")) for i in range(4))


@pytest.mark.parametrize('style', ['classic', 'windows7', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_ignore_microsoft_settings(style):
    game, cells = fixture()
    image, reference = render_board(game, style=style, visible_cells=cells)
    changed, result = render_board(game, style=style, visible_cells=cells, microsoft_gap_ratio=.2,
                                   microsoft_elevation=True, microsoft_elevation_ratio=.08)
    assert changed.tobytes() == image.tobytes()
    assert result == reference


@pytest.mark.parametrize('elevated', [False, True])
@pytest.mark.parametrize('covered,revealed', [('#707070', '#dedede'), ('#626262', '#2c2c2c')])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_palette_preserves_geometry_and_content(elevated, covered, revealed, monkeypatch):
    from random import Random
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.palette import BoardPalette

    game, cells = fixture()
    primary = BoardPalette(covered=covered, revealed=revealed, flag_fill='#123456')
    palette = primary
    options = dict(style='microsoft', visible_cells=cells, microsoft_elevation=elevated,
                   flag_design='classic', mine_design='classic')
    baseline, old = render_board(game, palette_override=primary, **options)
    original = renderer._draw_content
    states = []
    def record(*args, **kwargs):
        states.append(args[4])
        return original(*args, **kwargs)
    monkeypatch.setattr(renderer, '_draw_content', record)
    image, metadata = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert metadata[key] == old[key]
    assert metadata['style_parameters']['gap'] == old['style_parameters']['gap']
    assert metadata['style_parameters']['pitch'] == old['style_parameters']['pitch']
    assert set(states) >= {CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.FLAG, CellState.MINE}
    surfaces = metadata['style_parameters']['effective_palette']['surfaces']
    assert surfaces == microsoft.resolve_palette(palette)
