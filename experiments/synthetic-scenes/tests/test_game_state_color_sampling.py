"""Question mark and game-state color sampling."""

from random import Random

import numpy as np
import pytest

from synthetic_scenes.minesweeper.color_sampling import relative_luminance, limit_foreground_luminance
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS
from synthetic_scenes.minesweeper.contrast import feasible_luminance_ranges, minimum_contrast
from synthetic_scenes.minesweeper.digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS
from synthetic_scenes.minesweeper.game_state_color_sampling import (
    CONVENTIONAL_QUESTION_MARK_COLORS, LIGHT_CONVENTIONAL_QUESTION_MARK_COLORS,
    QUESTION_MARK_COLOR_MODE_WEIGHTS, sample_question_mark_color,
)


def test_question_mark_constants():
    assert QUESTION_MARK_COLOR_MODE_WEIGHTS == {'conventional': .5, 'custom': .5}
    assert CONVENTIONAL_QUESTION_MARK_COLORS == (DIGIT_COLORS[6], MICROSOFT_COLORS[6], GOOGLE_COLORS[6])
    assert CONVENTIONAL_QUESTION_MARK_COLORS == ('#000000', '#303030', '#424242')
    assert LIGHT_CONVENTIONAL_QUESTION_MARK_COLORS == ('#ffffff', '#eeeeee', '#dcdcdc')


@pytest.mark.parametrize('background,mode,inventory', [
    ('#ffffff', 'conventional', CONVENTIONAL_QUESTION_MARK_COLORS),
    ('#000000', 'conventional', LIGHT_CONVENTIONAL_QUESTION_MARK_COLORS),
    ('#ffffff', 'custom', DARK_COLORS), ('#000000', 'custom', LIGHT_COLORS),
])
def test_question_mark_selection_perturbed_once(monkeypatch, background, mode, inventory):
    from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
    calls = []
    monkeypatch.setattr(sampling, 'perturb_color', lambda color, rng: calls.append((color, rng)) or '#123456')
    class SelectingRandom:
        def choices(self, population, weights=None, *, k=1):
            assert tuple(population) == tuple(QUESTION_MARK_COLOR_MODE_WEIGHTS)
            assert tuple(weights) == tuple(QUESTION_MARK_COLOR_MODE_WEIGHTS.values())
            return [mode]
        def choice(self, values):
            assert values is inventory
            return values[-1]
    rng = SelectingRandom()
    group = 'light' if background == '#000000' else 'dark'
    assert sample_question_mark_color(background, rng) == limit_foreground_luminance('#123456', group)
    assert calls == [(inventory[-1], rng)]


def test_question_mark_limiting_when_perturbation_is_skipped():
    class NoPerturbationRandom:
        def choices(self, population, weights=None, *, k=1):
            return ['custom']
        def choice(self, population):
            return '#555555'
        def random(self):
            return 0.9
    result = sample_question_mark_color('#ffffff', NoPerturbationRandom())
    assert result == limit_foreground_luminance('#555555', 'dark')
    assert result != '#555555'


def test_question_mark_seeded_reproducibility():
    first, second = Random(42), Random(42)
    for background in ('#ffffff', '#000000', '#808080'):
        assert [sample_question_mark_color(background, first) for _ in range(20)] == [
            sample_question_mark_color(background, second) for _ in range(20)
        ]


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('appearance', ['default', 'light', 'dark'])
def test_covered_surface_sampling_and_renderer_fallback(style, appearance, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.palette import BoardPalette

    if appearance == 'default':
        palette = None
    else:
        primary = (BoardPalette(covered='#c0c0c0', revealed='#eeeeee') if appearance == 'light'
                   else BoardPalette(covered='#505050', revealed='#242424'))
        palette = sample_auxiliary_colors(style, primary, Random(42))
    color = sample_question_mark_color(palette.covered if palette else '#c0c0c0', Random(33))
    cells = np.array([[CellState.HIDDEN, CellState.QUESTION_MARK]])
    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    digit_palette = ['#123456'] * 8
    options = dict(style=style, visible_cells=cells, digit_palette=digit_palette,
                   font_sx=.9, font_sy=.85, font_dx=.05, font_dy=-.05)
    inks = []
    original = renderer.font_text
    def record(canvas, value, *args, **kwargs):
        if value == '?': inks.append(args[3])
        return original(canvas, value, *args, **kwargs)
    monkeypatch.setattr(renderer, 'font_text', record)
    baseline, before = renderer.render_board(game, palette_override=palette, **options)
    assert inks == ['#123456']
    if palette is None:
        palette = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
        # Geometry is checked against the same explicit surface below.
        baseline, before = renderer.render_board(game, palette_override=palette, **options)
    inks.clear()
    image, after = renderer.render_board(game, palette_override=palette.model_copy(update={'question_mark': color}), **options)
    assert inks == [color]
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]
    assert after['style_parameters']['effective_palette']['question_mark'] == color


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_unmodified_default_and_custom_digit_seven_fallback(style, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.digit_palettes import STYLE_PALETTES

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.QUESTION_MARK]])
    inks = []
    original = renderer.font_text
    def record(canvas, value, *args, **kwargs):
        if value == '?': inks.append(args[3])
        return original(canvas, value, *args, **kwargs)
    monkeypatch.setattr(renderer, 'font_text', record)
    baseline, before = renderer.render_board(game, style=style, visible_cells=cells)
    unchanged, after = renderer.render_board(game, style=style, visible_cells=cells, palette_override=None)
    assert baseline.tobytes() == unchanged.tobytes() and before == after
    assert inks == [STYLE_PALETTES.get(style, DIGIT_COLORS)[6]] * 2
    inks.clear()
    renderer.render_board(game, style=style, visible_cells=cells, digit_palette=['#123456'] * 8)
    assert inks == ['#123456']


def test_oklab_reference_values_and_distance():
    from synthetic_scenes.minesweeper.color_sampling import rgb_to_oklab, oklab_color_distance

    assert rgb_to_oklab('#000000') == pytest.approx((0, 0, 0), abs=1e-7)
    assert rgb_to_oklab('#ffffff') == pytest.approx((1, 0, 0), abs=1e-6)
    assert rgb_to_oklab('#ff0000') == pytest.approx((.627955, .224863, .125846), abs=1e-5)
    assert rgb_to_oklab('#00ff00') == pytest.approx((.866440, -.233888, .179498), abs=1e-5)
    assert rgb_to_oklab('#0000ff') == pytest.approx((.452014, -.032457, -.311528), abs=1e-5)
    assert oklab_color_distance('#ff0000', '#ff0000') == 0
    assert oklab_color_distance('#ff0000', '#00ff00') == oklab_color_distance('#00ff00', '#ff0000')
    assert oklab_color_distance('#ff0000', '#00ff00') > .1
    with pytest.raises(ValueError):
        rgb_to_oklab('#invalid')


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_revealed_representative_colors(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.contrast import revealed_surface_colors
    from synthetic_scenes.minesweeper.palette import BoardPalette

    default = revealed_surface_colors(style)
    assert default and default == revealed_surface_colors(style)
    assert len(default) == len(set(default))
    palette = BoardPalette(covered='#777777', revealed='#dddddd')
    custom = revealed_surface_colors(style, palette)
    assert custom and all(len(color) == 7 and color.startswith('#') for color in custom)
    if style == 'google':
        explicit = palette.model_copy(update={'revealed_alt': '#aabbcc'})
        assert revealed_surface_colors(style, explicit) == ('#dddddd', '#aabbcc')
    if style == 'microsoft':
        explicit = palette.model_copy(update={'revealed_rim': '#333333'})
        colors = revealed_surface_colors(style, explicit)
        assert colors[0] == '#dddddd' and colors[-1] == '#333333' and len(colors) == 9
    if style == 'windows7':
        from synthetic_scenes.minesweeper.styles.windows7 import revealed_gradient_colors, highlight_multiplier
        explicit = palette.model_copy(update={'revealed_dark': '#333333', 'revealed_light': '#777777'})
        colors = revealed_surface_colors(style, explicit)
        assert '#333333' in colors and '#777777' in colors
        assert revealed_gradient_colors('#333333', highlight_multiplier(explicit.revealed))[0] in colors
        assert revealed_gradient_colors('#777777', highlight_multiplier(explicit.revealed))[0] in colors


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_explosion_renderer_geometry_and_default(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.EXPLODED_MINE]])
    options = dict(style=style, visible_cells=cells, mine_design=design, mine_sx=.9, mine_rotation=10)
    baseline, old = render_board(game, **options)
    unchanged, same = render_board(game, palette_override=None, **options)
    assert unchanged.tobytes() == baseline.tobytes() and same == old
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#111111', exploded_fill='#55aa66')
    image, result = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert result[key] == old[key]
    assert result['style_parameters']['effective_palette']['symbol_overrides']['exploded_fill'] == '#55aa66'


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_legacy_explosion_renderer_compatibility(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.EXPLODED_MINE]])
    baseline, before = render_board(game, style=style, visible_cells=cells)
    image, after = render_board(game, style=style, visible_cells=cells,
                                palette_override=BoardPalette(covered='#777777', revealed='#eeeeee',
                                                             mine_body='#000000', exploded_fill='#e45b50'))
    assert baseline.size == image.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]


def test_oklab_chromatic_separation_with_similar_luminance():
    from synthetic_scenes.minesweeper.color_sampling import oklab_color_distance, relative_luminance
    red, green = '#ff0000', '#009500'
    assert abs(relative_luminance(red) - relative_luminance(green)) < .01
    assert oklab_color_distance(red, green) > .1


def test_wrong_flag_cross_geometry_and_order(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState
    from synthetic_scenes.minesweeper.game_state_colors import WRONG_FLAG_CROSS

    events = []
    monkeypatch.setattr(renderer, 'draw_mine', lambda *args, **kwargs: events.append(('mine',)))
    monkeypatch.setattr(renderer, 'line', lambda canvas, start, end, color, width: events.append((start, end, color, width)))
    renderer._draw_content(None, 10, 20, 40, CellState.WRONG_FLAG, None, ['#000000'] * 8,
                           False, 'classic', 'classic', {}, 1, 1, 0, 0, {}, {})
    assert events == [('mine',), ((18, 28), (42, 52), WRONG_FLAG_CROSS, 2.6),
                      ((42, 28), (18, 52), WRONG_FLAG_CROSS, 2.6)]


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_wrong_flag_renderer_geometry_and_defaults(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.WRONG_FLAG]])
    options = dict(style=style, visible_cells=cells, mine_design=design, mine_sx=.9, mine_rotation=10)
    baseline, before = render_board(game, **options)
    unchanged, same = render_board(game, palette_override=None, **options)
    assert unchanged.tobytes() == baseline.tobytes() and same == before
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#111111', wrong_flag_cross='#55aa66')
    image, after = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]
    assert after['style_parameters']['effective_palette']['symbol_overrides']['wrong_flag_cross'] == '#55aa66'


@pytest.mark.parametrize('flag_design,mine_design', [
    (None, None), ('classic', 'naval'), ('triangular', 'naval'), ('rectangular', 'naval'),
    ('swallowtail', 'naval'), ('waving', 'shaded'), ('outline', 'naval'),
])
def test_windows7_flag_over_mine_rendering_contract(monkeypatch, flag_design, mine_design):
    pytest.importorskip('skia')
    from copy import deepcopy
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game, get_visible_cells
    from synthetic_scenes.minesweeper.palette import BoardPalette

    game = generate_game(rows=3, columns=3, mine_count=3, status='lost', progress=.3, seed=42)
    position = next(tuple(map(int, point)) for point in np.argwhere(game['board'] == -1)
                    if tuple(point) != game['triggered_mine'])
    game['flags'][:] = False
    game['flags'][position] = True
    events = []
    original_flag, original_mine = renderer.draw_flag, renderer.draw_mine
    def flag(*args, **kwargs):
        events.append(('flag', args[1:3], kwargs))
        return original_flag(*args, **kwargs)
    def mine(*args, **kwargs):
        events.append(('mine', args[1:3], kwargs))
        return original_mine(*args, **kwargs)
    monkeypatch.setattr(renderer, 'draw_flag', flag)
    monkeypatch.setattr(renderer, 'draw_mine', mine)
    options = dict(style='windows7', cell_size=40, flag_design=flag_design, mine_design=mine_design)
    if flag_design is not None:
        options.update(flag_dx=.05, flag_rotation=10, mine_dx=-.05, mine_rotation=-10)
    visible = get_visible_cells(game)
    assert visible[position] == CellState.FLAG
    image, before = renderer.render_board(game, **options)
    target = (position[1] * 40, position[0] * 40)
    target_events = [event for event in events if event[1] == target]
    assert [event[0] for event in target_events] == ['mine', 'flag']
    assert before['opened_surfaces'][position[0]][position[1]]
    events.clear()
    palette = BoardPalette(covered='#ffffff', revealed='#000000', flag_fill='#444444',
                           flag_ink='#666666', mine_body='#ffffff')
    colored, after = renderer.render_board(game, palette_override=palette, **options)
    target_events = [event for event in events if event[1] == target]
    assert [event[0] for event in target_events] == ['mine', 'flag']
    assert target_events[0][2]['body'] == '#ffffff'
    assert target_events[1][2]['fill'] == '#444444'
    assert target_events[1][2]['ink'] == '#666666'
    compound_mine_options = target_events[0][2]
    compound_flag_options = target_events[1][2]
    assert image.size == colored.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert before[key] == after[key]
    assert np.array_equal(get_visible_cells(game), visible)
    active = deepcopy(game)
    active['status'] = 'active'
    events.clear()
    _, active_metadata = renderer.render_board(active, palette_override=palette, **options)
    active_events = [event for event in events if event[1] == target]
    assert [event[0] for event in active_events] == ['flag']
    assert active_events[0][2] == compound_flag_options
    assert not active_metadata['opened_surfaces'][position[0]][position[1]]
    ordinary_mine = deepcopy(game)
    ordinary_mine['flags'][position] = False
    events.clear()
    _, mine_metadata = renderer.render_board(ordinary_mine, palette_override=palette, **options)
    mine_events = [event for event in events if event[1] == target]
    assert [event[0] for event in mine_events] == ['mine']
    assert mine_events[0][2] == compound_mine_options
    assert mine_metadata['opened_surfaces'][position[0]][position[1]]


def test_windows7_default_flag_uses_independent_classic_without_backing(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    calls = []
    monkeypatch.setattr(symbols, 'flag', lambda *args, **kwargs: pytest.fail('legacy backing used'))
    monkeypatch.setattr(symbols, 'draw_independent_flag', lambda *args, **kwargs: calls.append((args, kwargs)))
    symbols.draw_flag(None, 10, 20, 40, 'windows7', fill='#112233', ink='#445566')
    assert len(calls) == 1
    args, options = calls[0]
    assert args[1:] == (10, 20, 40, 40, 'classic')
    assert options['fill'] == '#112233' and options['ink'] == '#445566'
    assert options['base'] == 'trapezium' and options['scale'] == .62


def test_windows7_default_flag_matches_explicit_classic():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import render_board
    game = generate_game(rows=1, columns=1, mine_count=0, seed=7)
    cells = np.array([[CellState.FLAG]])
    default, before = render_board(game, style='windows7', visible_cells=cells)
    explicit, after = render_board(game, style='windows7', visible_cells=cells, flag_design='classic')
    assert default.tobytes() == explicit.tobytes()
    assert before == after


def test_special_states_reuse_finalized_mine_body(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState

    bodies = []
    monkeypatch.setattr(renderer, 'draw_mine', lambda *args, **kwargs: bodies.append(kwargs['body']))
    monkeypatch.setattr(renderer, 'draw_flag', lambda *args, **kwargs: None)
    monkeypatch.setattr(renderer, 'rect', lambda *args, **kwargs: None)
    monkeypatch.setattr(renderer, '_draw_wrong_flag', lambda *args, **kwargs: None)
    for state, under_flag in ((CellState.MINE, False), (CellState.EXPLODED_MINE, False),
                              (CellState.WRONG_FLAG, False), (CellState.FLAG, True)):
        renderer._draw_content(None, 0, 0, 40, state, None, ['#000000'] * 8,
                               under_flag, 'windows7', 'classic',
                               {'mine_body': '#234567', 'exploded_fill': '#eeeeee',
                                'wrong_flag_cross': '#ff0000'}, 1, 1, 0, 0, {}, {})
    assert bodies == ['#234567'] * 4
