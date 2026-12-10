"""Windows 7 shadow and board-wide lighting contracts."""
import itertools
import math

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper import renderer
from synthetic_scenes.minesweeper.styles import windows7
from synthetic_scenes.schema import GameAppearance


LIGHTS = ('banded', 'linear', 'uniform', 'single_band', 'radial')


@pytest.mark.parametrize('palette', [None, {'covered': '#566778', 'revealed': '#ddddee'}])
@pytest.mark.usefixtures("prepared_fonts")
def test_default_matches_solid_shadow_reference(monkeypatch, palette):
    game = generate_game(status='lost', progress=.85, seed=42)
    image, metadata = renderer.render_board(game, style='windows7', cell_size=13, palette_override=palette)

    def reference_opened(canvas, x, y, s, palette, light, neighbors, **options):
        tone = windows7.mix(palette['opened_dark'], palette['opened_light'], light)
        opened_edge = palette.get('opened_edge')
        edge = palette['edge'] if opened_edge is None else opened_edge
        windows7.rect(canvas, x, y, s, s, windows7.mix(edge, tone, .62) if opened_edge is None else opened_edge)
        rim = (windows7.mix(tone, '#ffffff', .65) if opened_edge is None
               else windows7.adjust_lightness(tone, .08))
        windows7.rect(canvas, x+.026*s, y+.026*s, .948*s, .948*s, rim)
        windows7.gradient(canvas, x+.075*s, y+.075*s, .85*s, .85*s,
                          windows7.mix(tone, '#ffffff', .23), tone)
        if neighbors.get('top_covered', False):
            windows7.rect(canvas, x, y, s, .07*s, windows7.mix(tone, edge, .30))
        if neighbors.get('left_covered', False):
            windows7.rect(canvas, x, y, .055*s, s, windows7.mix(tone, edge, .30))

    monkeypatch.setattr(windows7, '_opened', reference_opened)
    previous, previous_metadata = renderer.render_board(game, style='windows7', cell_size=13, palette_override=palette)
    assert image.tobytes() == previous.tobytes()
    assert metadata == previous_metadata


@pytest.mark.parametrize('enabled', [False, True])
@pytest.mark.parametrize('top_covered,left_covered', tuple(itertools.product((False, True), repeat=2)))
@pytest.mark.parametrize('size', [8, 13, 32])
def test_covered_shadow_width_color_and_eligibility(monkeypatch, enabled, top_covered, left_covered, size):
    calls = []
    for name in ('rect', 'gradient'):
        monkeypatch.setattr(windows7, name, lambda *args, _name=name: calls.append((_name, args)))
    palette = windows7.THEMES['default']
    windows7._opened(None, 10, 20, size, palette, .55,
                     {'top_covered': top_covered, 'left_covered': left_covered},
                     covered_shadow=enabled)
    shadows = calls[3:]
    expected = []
    if enabled and top_covered:
        expected.append((10, 20, size, .07 * size))
    if enabled and left_covered:
        expected.append((10, 20, .055 * size, size))
    tone = windows7.mix(palette['opened_dark'], palette['opened_light'], .55)
    shadow = windows7.mix(tone, palette['edge'], .30)
    assert len(shadows) == len(expected)
    for (name, args), bounds in zip(shadows, expected):
        assert name == 'rect'
        assert args[1:5] == pytest.approx(bounds)
        assert args[5] == shadow


@pytest.mark.usefixtures("prepared_fonts")
def test_covered_shadow_changes_pixels_without_changing_annotations():
    game = generate_game(rows=2, columns=2, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    enabled, reference = renderer.render_board(game, style='windows7', visible_cells=cells)
    disabled, result = renderer.render_board(game, style='windows7', visible_cells=cells,
                                             windows7_covered_shadow=False)
    assert enabled.size == disabled.size
    assert enabled.tobytes() != disabled.tobytes()
    assert result == reference


@pytest.mark.parametrize('style', LIGHTS)
@pytest.mark.parametrize('rows,columns', [(1, 1), (1, 7), (7, 1), (9, 9), (16, 30), (60, 100)])
def test_lighting_is_deterministic_and_in_range(style, rows, columns):
    assert GameAppearance(style='windows7', windows7_lighting_style=style).windows7_lighting_style == style
    values = [windows7.board_lighting(r, c, rows, columns, style)
              for r in range(rows) for c in range(columns)]
    assert all(math.isfinite(value) and 0 <= value <= 1 for value in values)
    assert values == [windows7.board_lighting(r, c, rows, columns, style)
                      for r in range(rows) for c in range(columns)]
    if style == 'uniform':
        assert set(values) == {.55}
    if style == 'banded':
        assert values == [windows7.lighting(r, c) for r in range(rows) for c in range(columns)]


def test_neighbors_do_not_treat_board_edges_as_covered():
    opened = np.array([[True, True], [True, True]])
    assert not renderer._neighbors(opened, 0, 0)['top_covered']
    assert not renderer._neighbors(opened, 0, 0)['left_covered']
    opened[0, 1] = False
    opened[1, 0] = False
    neighbors = renderer._neighbors(opened, 1, 1)
    assert neighbors['top_covered'] and neighbors['left_covered']


@pytest.mark.parametrize('style', ['linear', 'single_band', 'radial'])
def test_board_relative_lighting_scales_with_dimensions(style):
    for row, col in ((0, 0), (4, 4), (8, 8), (2, 6)):
        assert windows7.board_lighting(row, col, 9, 9, style) == pytest.approx(
            windows7.board_lighting(row*2, col*3, 17, 25, style))


@pytest.mark.parametrize('style', LIGHTS)
@pytest.mark.usefixtures("prepared_fonts")
def test_render_styles_preserve_geometry_and_content(monkeypatch, style):
    game = generate_game(status='lost', progress=.85, seed=42)
    options = {'flag_design': 'classic', 'mine_design': 'classic', 'font_sx': .9}
    baseline, reference = renderer.render_board(game, style='windows7', **options)
    states = []
    original = renderer._draw_content
    def record(*args, **kwargs):
        states.append(args[4])
        return original(*args, **kwargs)
    monkeypatch.setattr(renderer, '_draw_content', record)
    image, result = renderer.render_board(
        game, style='windows7', windows7_lighting_style=style,
        windows7_covered_shadow=False, **options,
    )
    assert image.size == baseline.size
    assert result == reference
    annotated = np.asarray(result['cell_states'])
    drawn = np.array(states).reshape(annotated.shape)
    assert np.array_equal(drawn, np.where(annotated == CellState.FLAG_ON_MINE, CellState.FLAG, annotated))
    assert CellState.FLAG in states and CellState.MINE in states
    assert any(1 <= state <= 8 for state in states)


@pytest.mark.parametrize('options', [
    {'windows7_covered_shadow': 0}, {'windows7_covered_shadow': 1},
    {'windows7_covered_shadow': 'false'}, {'windows7_covered_shadow': None},
    {'windows7_lighting_style': 'unknown'},
])
def test_invalid_options(options):
    with pytest.raises(ValidationError):
        GameAppearance(**options)
    with pytest.raises(ValueError):
        renderer.render_board(generate_game(), **options)


@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwards_options():
    from synthetic_scenes.render import render_scene

    options = {'windows7_covered_shadow': False, 'windows7_lighting_style': 'radial'}
    content = {'rows': 4, 'columns': 5, 'mine_count': 3, 'status': 'active',
               'progress': .4, 'seed': 42, 'appearance': {'style': 'windows7'}}
    request = {'mode': 'grid', 'seed': 42, 'windows': [{'type': 'minesweeper', 'content': content}]}
    baseline, _, original = render_scene(request, details=('cell',))
    content['appearance'].update(options)
    image, resolved, result = render_scene(request, details=('scene', 'cell'))
    assert image.size == baseline.size and image.tobytes() != baseline.tobytes()
    assert result['boards'][0]['cell_boxes'] == original['boards'][0]['cell_boxes']
    appearance = resolved['windows'][0]['content']['appearance']
    assert all(appearance[key] == value for key, value in options.items())


@pytest.mark.parametrize('style', ['classic', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_other_styles_ignore_windows7_options(style):
    game = generate_game(status='active', progress=.4, seed=42)
    baseline, reference = renderer.render_board(game, style=style)
    image, result = renderer.render_board(game, style=style, windows7_covered_shadow=False,
                                          windows7_lighting_style='radial')
    assert image.tobytes() == baseline.tobytes()
    assert result == reference


@pytest.mark.parametrize('lighting_style', LIGHTS)
@pytest.mark.parametrize('covered_shadow', [False, True])
@pytest.mark.usefixtures("prepared_fonts")
def test_sampled_palette_preserves_geometry_and_content(lighting_style, covered_shadow, monkeypatch):
    from random import Random
    from synthetic_scenes.minesweeper.palette import BoardPalette

    game = generate_game(status='lost', progress=.85, seed=42)
    primary = BoardPalette(covered='#607080', revealed='#c0d0e0', flag_fill='#123456')
    palette = primary
    options = {'windows7_lighting_style': lighting_style, 'windows7_covered_shadow': covered_shadow,
               'flag_design': 'classic', 'mine_design': 'classic'}
    baseline, old = renderer.render_board(game, style='windows7', palette_override=primary, **options)
    states = []
    original = renderer._draw_content
    def record(*args, **kwargs):
        states.append(args[4])
        return original(*args, **kwargs)
    monkeypatch.setattr(renderer, '_draw_content', record)
    image, result = renderer.render_board(game, style='windows7', palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert result[key] == old[key]
    annotated = np.asarray(result['cell_states'])
    drawn = np.array(states).reshape(annotated.shape)
    assert np.array_equal(drawn, np.where(annotated == CellState.FLAG_ON_MINE, CellState.FLAG, annotated))
    assert CellState.FLAG in states and CellState.MINE in states
    assert any(1 <= state <= 8 for state in states)
    surfaces = result['style_parameters']['effective_palette']['surfaces']
    assert surfaces == windows7.resolve_palette(palette)


def test_custom_highlight_multiplier_uses_relative_luminance():
    from synthetic_scenes.color.hex import hex_relative_luminance

    assert windows7.highlight_multiplier('#000000') == pytest.approx(0.25)
    assert windows7.highlight_multiplier('#ffffff') == 1.0
    assert windows7.highlight_multiplier('#808080') == pytest.approx(
        0.25 + 2.5 * hex_relative_luminance('#808080'),
    )
    assert windows7.highlight_multiplier('#eeeeee') == 1.0


def test_custom_revealed_frame_and_gradient(monkeypatch):
    calls = []
    for name in ('rect', 'gradient'):
        monkeypatch.setattr(windows7, name, lambda *args, _name=name: calls.append((_name, args)))
    palette = {'edge': '#444444', 'opened_edge': '#222222',
               'opened_dark': '#303030', 'opened_light': '#505050'}
    multiplier = windows7.highlight_multiplier('#242424')
    windows7._opened(None, 0, 0, 32, palette, .5, {}, covered_shadow=False, highlight=multiplier)
    tone = windows7.mix('#303030', '#505050', .5)
    assert calls[1][1][5] == windows7.adjust_lightness(tone, .08)
    assert calls[2][1][5] == windows7.mix(tone, '#ffffff', .23 * multiplier)
    assert calls[2][1][6] == tone
    assert calls[0][1][5] == palette['opened_edge']
    first = calls[:]
    calls.clear()
    windows7._opened(None, 0, 0, 32, palette, .5, {}, covered_shadow=False, highlight=multiplier)
    assert calls == first


@pytest.mark.parametrize('theme', ['default', 'blue', 'green'])
def test_builtin_revealed_rim_uses_original_mix(monkeypatch, theme):
    calls = []
    for name in ('rect', 'gradient'):
        monkeypatch.setattr(windows7, name, lambda *args, _name=name: calls.append((_name, args)))
    palette = windows7.THEMES[theme]
    windows7._opened(None, 0, 0, 32, palette, .5, {}, covered_shadow=False)
    tone = windows7.mix(palette['opened_dark'], palette['opened_light'], .5)
    assert calls[1][1][5] == windows7.mix(tone, '#ffffff', .65)
    assert calls[2][1][6] == tone


@pytest.mark.parametrize('lighting_style', LIGHTS)
@pytest.mark.parametrize('covered_shadow', [False, True])
@pytest.mark.usefixtures("prepared_fonts")
def test_custom_highlights_are_board_level_and_preserve_geometry(monkeypatch, lighting_style, covered_shadow):
    from synthetic_scenes.minesweeper.palette import BoardPalette

    game = generate_game(rows=2, columns=3, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN, CellState.REVEALED_EMPTY],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY]])
    palette = BoardPalette(covered='#808080', revealed='#242424')
    options = dict(style='windows7', palette_override=palette, visible_cells=cells,
                   windows7_lighting_style=lighting_style, windows7_covered_shadow=covered_shadow)
    original = windows7.highlight_multiplier
    calls = []
    def record(color):
        calls.append(color)
        return original(color)
    monkeypatch.setattr(windows7, 'highlight_multiplier', record)
    image, metadata = renderer.render_board(game, **options)
    assert calls == [palette.covered, palette.revealed]
    assert original(palette.covered) > original(palette.revealed)
    assert metadata['style_parameters']['effective_palette']['surfaces'] == windows7.resolve_palette(palette)
    monkeypatch.setattr(windows7, 'highlight_multiplier', lambda color: 1.0)
    unattenuated, baseline = renderer.render_board(game, **options)
    assert image.size == unattenuated.size
    assert image.tobytes() != unattenuated.tobytes()
    assert metadata == baseline


@pytest.mark.usefixtures("prepared_fonts")
def test_bright_custom_palette_keeps_full_highlights(monkeypatch):
    game = generate_game(rows=1, columns=2, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    options = {'style': 'windows7', 'visible_cells': cells,
               'palette_override': {'covered': '#eeeeee', 'revealed': '#ffffff'}}
    image, metadata = renderer.render_board(game, **options)
    monkeypatch.setattr(windows7, 'highlight_multiplier', lambda color: 1.0)
    reference, reference_metadata = renderer.render_board(game, **options)
    assert image.tobytes() == reference.tobytes()
    assert metadata == reference_metadata


@pytest.mark.parametrize('theme', ['default', 'blue', 'green'])
@pytest.mark.usefixtures("prepared_fonts")
def test_builtin_themes_do_not_compute_custom_highlight(monkeypatch, theme):
    game = generate_game(rows=1, columns=2, mine_count=0, status='new', seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    baseline, old = renderer.render_board(game, style='windows7', theme=theme, visible_cells=cells)
    def unexpected(color):
        raise AssertionError('built-in themes must not compute custom highlight multipliers')
    monkeypatch.setattr(windows7, 'highlight_multiplier', unexpected)
    image, metadata = renderer.render_board(game, style='windows7', theme=theme, visible_cells=cells)
    assert image.tobytes() == baseline.tobytes()
    assert metadata == old


def test_covered_glass_components_use_covered_highlight(monkeypatch):
    calls = []
    for name in ('rect', 'rounded_rect', '_glass_body'):
        monkeypatch.setattr(windows7, name, lambda *args, _name=name: calls.append((_name, args)))
    palette = {'dark': '#303030', 'light': '#505050', 'edge': '#202020', 'glass_shadow': '#000000'}
    multiplier = windows7.highlight_multiplier('#303030')
    windows7._hidden(None, 0, 0, 32, palette, .5, highlight=multiplier)
    tone = windows7.mix(palette['dark'], palette['light'], .5)
    assert calls[1][1][-1] == windows7.mix(tone, '#ffffff', .35 * multiplier)
    assert calls[3][0] == '_glass_body' and calls[3][1][-1] == multiplier
    assert calls[4][1][-1] == windows7.mix(tone, '#ffffff', .55 * multiplier)
