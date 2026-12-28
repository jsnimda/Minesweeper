"""Measurement and fitting use the same logical game and rendering options."""
from copy import deepcopy

import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes import render


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def content(style):
    return {'rows': 4, 'columns': 5, 'mine_count': 3, 'status': 'new',
            'progress': 0., 'seed': 4, 'elapsed_seconds': 0,
            'appearance': {'style': style, 'cell_size': 24, 'zoom': 1.25,
                           'region_padding_scale': 1.7, 'microsoft_gap_ratio': .4,
                           'rounded_gap_ratio': .35}}


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('mode', ['grid', 'game'])
@pytest.mark.usefixtures("prepared_fonts")
def test_measurement_matches_rendering_for_each_style(style, mode):
    spec = content(style)
    game = render.game_from_content(spec)
    renderer = render_board if mode == 'grid' else render_game_region
    image, _ = renderer(game, **spec['appearance'])
    assert image.size == render.measure_content(spec, 24, mode)


@pytest.mark.parametrize("marker_request, count, limit", [
    ({"question_mark_count": 1}, 1, 0),
    ({"question_mark_limit": 3}, 0, 3),
])
def test_logical_game_fields_are_forwarded_once(monkeypatch, marker_request, count, limit):
    calls = []
    monkeypatch.setattr(render, 'generate_game', lambda **kwargs: calls.append(kwargs) or 'game')
    spec = content('classic') | {'status': 'active', 'progress': .4, 'elapsed_seconds': 1234,
                                 'generation_mode': 'targeted', 'target_number': 2} | marker_request
    assert render.game_from_content(spec) == 'game'
    assert calls == [dict(rows=4, columns=5, mine_count=3, status='active', progress=.4,
                          seed=4, elapsed_seconds=1234, mode='targeted', target_number=2,
                          gameplay_options=None, question_mark_count=count, question_mark_limit=limit)]


@pytest.mark.usefixtures("prepared_fonts")
def test_measurement_derives_counter_once_from_logical_game(monkeypatch):
    spec = content('rounded')
    game = render.game_from_content(spec)
    game['flags'][0, 0] = True
    game['elapsed_seconds'] = 12345
    calls = []
    monkeypatch.setattr(render, 'game_from_content', lambda value: calls.append(value) or game)
    image, _ = render_game_region(game, **spec['appearance'])
    assert render.measure_content(spec, 24, 'game') == image.size
    assert len(calls) == 1


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_plan_uses_supplied_game_counter_and_elapsed(style, monkeypatch):
    spec = content(style)
    game = generate_game(rows=4, columns=5, mine_count=3, status='new', seed=4)
    game['elapsed_seconds'] = 12345
    game['flags'][0, 0] = True
    options = {**spec['appearance'], 'zoom': 1.25 * 1.5}
    image, _ = render_game_region(game, **options)
    actual = render.measure_content(spec, 24, 'game', remaining=render._counter(game),
                                    elapsed=game['elapsed_seconds'], display_scale=1.5)
    assert actual == image.size
    monkeypatch.setattr(render, 'game_from_content', lambda spec: pytest.fail('game was regenerated'))
    desktop = {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'}
    plan = render.plan_game_windows([(0, spec)], (2000, 1500), desktop, 5, 1.5,
                                    generated_games={0: game})
    left, top, right, bottom = plan[0]['box']
    assert (right - left, bottom - top) == render.window_size(actual, style='modern', scale=1.5)
    assert plan[0]['cell_size'] == 24


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_scene_uses_same_plan_and_preserves_requested_appearance(style):
    spec = content(style)
    scene = {'mode': 'desktop', 'seed': 7, 'layout_seed': 5,
             'screen': {'width': 1200, 'height': 900, 'scale': 1.5},
             'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
             'wallpaper': {'category': 'procedural', 'seed': 8},
             'windows': [{'type': 'minesweeper', 'content': spec}]}
    before = deepcopy(scene)
    game = render.game_from_content(spec)
    plan = render.plan_game_windows([(0, spec)], (1200, 900), scene['desktop'], 5, 1.5,
                                    generated_games={0: game})
    _, resolved, annotations = render.render_scene(scene, details=('scene',))
    board = annotations['boards'][0]
    assert scene == before and resolved['windows'] == before['windows']
    assert board['window_box'] == plan[0]['box']
    assert board['requested_cell_size'] == 24
    assert board['resolved_cell_size'] == plan[0]['cell_size']
    assert board['requested_zoom'] == 1.25 and board['requested_display_scale'] == 1.5


@pytest.mark.usefixtures("prepared_fonts")
def test_fitting_reuses_one_game_and_leaves_input_unchanged_on_failure(monkeypatch):
    spec = content('rounded')
    actual_generate = render.game_from_content
    calls = []
    def generate(request):
        calls.append(request)
        return actual_generate(request)
    monkeypatch.setattr(render, 'game_from_content', generate)
    before = deepcopy(spec)
    with pytest.raises(render.PlacementError):
        render.fit_standalone(spec, 'game', {'max_dimension': 1, 'max_pixels': 1}, 8)
    assert spec == before and len(calls) == 1
    calls.clear()
    budget = {'max_dimension': 10000, 'max_pixels': 100_000_000}
    render.fit_standalone(spec, 'game', budget, 8)
    assert spec == before and len(calls) == 1
    calls.clear()
    render.fit_standalone(spec, 'grid', budget, 8)
    assert not calls


@pytest.mark.usefixtures("prepared_fonts")
def test_fitting_finds_largest_size_with_custom_gap_and_padding():
    spec = content('microsoft')
    target = render.measure_content(spec, 16, 'game')
    budget = {'max_dimension': max(target), 'max_pixels': target[0] * target[1]}
    expected = max(cell for cell in range(8, 25)
                   if (lambda size: max(size) <= budget['max_dimension']
                       and size[0] * size[1] <= budget['max_pixels'])(
                           render.measure_content(spec, cell, 'game')))
    render.fit_standalone(spec, 'game', budget, 8)
    assert spec['appearance']['cell_size'] == expected


def test_missing_cell_size_uses_render_default_without_adding_it():
    spec = content('flat')
    del spec['appearance']['cell_size']
    before = deepcopy(spec)
    render.fit_standalone(spec, 'grid', {'max_dimension': 10000, 'max_pixels': 100_000_000}, 8)
    assert spec == before
    with pytest.raises(ValueError, match='Unknown content mode'):
        render.measure_content(spec, 32, 'desktop')


def test_preflight_requires_reproducible_games_without_reusable_state():
    spec = content('classic') | {'seed': None}
    budget = {'max_dimension': 10000, 'max_pixels': 100_000_000}
    with pytest.raises(ValueError, match='reproducible game seed'):
        render.fit_standalone(spec, 'game', budget, 8)
    desktop = {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'}
    with pytest.raises(ValueError, match='reproducible game seeds'):
        render.plan_game_windows([(0, spec)], (1000, 800), desktop, 5)
    game = render.game_from_content(spec)
    assert 0 in render.plan_game_windows([(0, spec)], (1000, 800), desktop, 5,
                                         generated_games={0: game})


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.parametrize("cell_details", [False, True])
@pytest.mark.usefixtures("prepared_fonts")
def test_game_region_translates_grid_annotations_without_changing_types(style, cell_details):
    game = generate_game(rows=3, columns=4, mine_count=2, status="new", seed=8)
    options = {"style": style, "cell_size": 23, "cell_details": cell_details}
    _, grid = render_board(game, **options)
    _, region = render_game_region(game, **options)
    gx, gy = region["grid_origin"]
    assert all(type(value) is int for value in region["grid_origin"])
    assert region["coordinate_space"] == "game_region"
    assert region["boxes"]["grid"] == (gx, gy, gx + grid["boxes"]["grid"][2], gy + grid["boxes"]["grid"][3])
    assert all(type(value) is int for value in region["boxes"]["grid"])
    if cell_details:
        assert region["x_edges"] == [value + gx for value in grid["x_edges"]]
        assert region["y_edges"] == [value + gy for value in grid["y_edges"]]
        for old_row, new_row in zip(grid["cell_boxes"], region["cell_boxes"]):
            for (left, top, right, bottom), box in zip(old_row, new_row):
                assert box == (left + gx, top + gy, right + gx, bottom + gy)
                assert all(type(value) is int for value in box)
        assert all(type(value) is float for value in region["x_edges"] + region["y_edges"])
    else:
        assert "cell_boxes" not in region
        assert "x_edges" not in region
        assert "y_edges" not in region


@pytest.mark.parametrize('style', ['google', 'flat'])
@pytest.mark.usefixtures('prepared_fonts')
def test_fitting_includes_exterior_padding(style):
    spec = content(style)
    spec['appearance']['region_padding_scale'] = 2.0
    spec['appearance']['cell_size'] = 48
    target = render.measure_content(spec, 24, 'game')
    budget = {'max_dimension': max(target), 'max_pixels': target[0] * target[1]}
    expected = max(cell for cell in range(8, 49)
                   if (lambda size: max(size) <= budget['max_dimension']
                       and size[0] * size[1] <= budget['max_pixels'])(
                           render.measure_content(spec, cell, 'game')))
    render.fit_standalone(spec, 'game', budget, 8)
    assert spec['appearance']['cell_size'] == expected < 48
    image, _ = render_game_region(render.game_from_content(spec), **spec['appearance'])
    assert image.size == render.measure_content(spec, expected, 'game')

    # Give the unpadded requested window an exact work area. The padded
    # window must shrink, while its minimum-size counterpart still fits.
    desktop = {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light',
               'show_taskbar': False}
    spec['appearance']['cell_size'] = 48
    unpadded = deepcopy(spec)
    del unpadded['appearance']['region_padding_scale']
    game = render.game_from_content(spec)
    scale = 1.25
    def window_for(request, cell):
        content_size = render.measure_content(request, cell, 'game', remaining=render._counter(game),
                                              elapsed=game['elapsed_seconds'], display_scale=scale)
        return render.window_size(content_size, style='modern', scale=scale)

    work_size = window_for(unpadded, 48)
    padded_requested = window_for(spec, 48)
    padded_minimum = window_for(spec, 12)
    assert all(a <= b for a, b in zip(padded_minimum, work_size))
    assert any(a > b for a, b in zip(padded_requested, work_size))
    assert render._work_area(work_size, desktop, scale) == (0, 0, *work_size)
    plain_plan = render.plan_game_windows([(0, unpadded)], work_size, desktop, 5, scale,
                                          generated_games={0: game})
    assert plain_plan[0]['cell_size'] == 48
    plan = render.plan_game_windows([(0, spec)], work_size, desktop, 5, scale,
                                    generated_games={0: game})
    cell = plan[0]['cell_size']
    assert 12 <= cell < 48
    x, y, right, bottom = plan[0]['box']
    assert (right - x, bottom - y) == window_for(spec, cell)
    assert 0 <= x < right <= work_size[0] and 0 <= y < bottom <= work_size[1]


@pytest.mark.parametrize('mode', ['game', 'desktop'])
@pytest.mark.usefixtures('prepared_fonts')
def test_prepared_scene_matches_ordinary_and_avoids_duplicate_work(mode, monkeypatch):
    spec = content('rounded') | {'status': 'active', 'progress': .4, 'question_mark_limit': 2}
    request = {'mode': mode, 'seed': 7, 'windows': [{'type': 'minesweeper', 'content': spec}]}
    if mode == 'desktop':
        request.update(layout_seed=5, screen={'width': 1200, 'height': 900, 'scale': 1.5},
                       desktop={'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
                       wallpaper={'category': 'procedural', 'seed': 8})
    ordinary = render.render_scene(deepcopy(request), details=('scene', 'cell', 'mine'))
    calls = {'games': 0, 'plans': 0}
    generate, plan_windows = render.game_from_content, render.plan_game_windows
    def counted_game(spec):
        calls['games'] += 1
        return generate(spec)
    def counted_plan(*args, **kwargs):
        calls['plans'] += 1
        return plan_windows(*args, **kwargs)
    monkeypatch.setattr(render, 'game_from_content', counted_game)
    monkeypatch.setattr(render, 'plan_game_windows', counted_plan)
    if mode == 'desktop':
        games = {}
        plan = render.plan_game_windows([(0, spec)], (1200, 900), request['desktop'], 5, 1.5,
                                        prepared_games=games)
    else:
        game = render.fit_standalone(spec, mode, {'max_dimension': 4096, 'max_pixels': 12_000_000}, 8)
        games, plan = {0: game}, None
    actual = render.render_scene(request, details=('scene', 'cell', 'mine'),
                                 generated_games=games, window_plan=plan)
    assert actual[0].tobytes() == ordinary[0].tobytes()
    assert actual[1:] == ordinary[1:]
    assert calls == {'games': 1, 'plans': int(mode == 'desktop')}


@pytest.mark.usefixtures('prepared_fonts')
def test_rejected_placement_does_not_render_or_load_wallpaper(monkeypatch):
    # Even at the planner's minimum cell size, the grid exceeds the screen.
    spec = content('classic') | {'rows': 30, 'columns': 30}
    size = (320, 240)
    request = {'mode': 'desktop', 'seed': 7, 'layout_seed': 5,
               'screen': {'width': size[0], 'height': size[1], 'scale': 1.0},
               'desktop': {'shell': 'taskbar', 'style': 'modern', 'color_scheme': 'light'},
               'wallpaper': {'category': 'procedural', 'seed': 8},
               'windows': [{'type': 'minesweeper', 'content': spec}]}
    monkeypatch.setattr(render, '_wallpaper', lambda *a, **k: pytest.fail('wallpaper loaded'))
    monkeypatch.setattr(render, 'render_game_region', lambda *a, **k: pytest.fail('pixels rendered'))
    with pytest.raises(render.PlacementError, match='Could not fit Minesweeper windows'):
        render.render_scene(request)
    with pytest.raises(render.PlacementError, match='Could not fit Minesweeper windows'):
        render.plan_game_windows([(0, spec)], size, request['desktop'], 5, prepared_games={})
