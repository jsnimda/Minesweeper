"""Classic surface geometry preserves board structure and content."""
import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.renderer import render_board
from synthetic_scenes.minesweeper.styles import classic
from synthetic_scenes.schema import GameAppearance


@pytest.mark.usefixtures("prepared_fonts")
def test_default_matches_previous_drawing_operations(monkeypatch):
    game = generate_game(status='lost', progress=.85, seed=42)
    current, current_meta = render_board(game, style='classic', cell_size=13)

    def legacy(canvas, x, y, s, opened, row, col, theme, neighbors, *, palette=None, **options):
        face, highlight, shadow = classic.THEMES[theme]
        if opened:
            classic.rect(canvas, x, y, s, s, shadow)
            t = s / 16
            classic.rect(canvas, x+t, y+t, s-t, s-t, face)
        else:
            t = s * .125
            classic.rect(canvas, x, y, s, s, shadow)
            classic.polygon(canvas, [(x, y), (x+s, y), (x, y+s)], highlight)
            classic.rect(canvas, x+t, y+t, s-2*t, s-2*t, face)

    monkeypatch.setattr(classic, 'draw_surface', legacy)
    previous, previous_meta = render_board(game, style='classic', cell_size=13)
    assert current.tobytes() == previous.tobytes()
    assert current_meta == previous_meta


@pytest.mark.parametrize('orientation', ['top_left', 'bottom_right'])
@pytest.mark.parametrize('size,bevel,border', [(8, .06, .02), (13, .19, .09)])
def test_fractional_surface_coordinates(monkeypatch, orientation, size, bevel, border):
    rectangles = []
    monkeypatch.setattr(classic, 'rect', lambda canvas, x, y, w, h, fill: rectangles.append((x, y, w, h)))
    monkeypatch.setattr(classic, 'polygon', lambda *args: None)
    classic.draw_surface(None, 0, 0, size, False, 0, 0, 'default', {}, bevel_ratio=bevel)
    thickness = size * bevel
    assert rectangles[-1] == pytest.approx((thickness, thickness, size-2*thickness, size-2*thickness))
    rectangles.clear()
    classic.draw_surface(None, 0, 0, size, True, 0, 0, 'default', {},
                         border_ratio=border, border_orientation=orientation)
    thickness = size * border
    offset = thickness if orientation == 'top_left' else 0
    assert rectangles[-1] == pytest.approx((offset, offset, size-thickness, size-thickness))


@pytest.mark.parametrize('orientation', ['top_left', 'bottom_right'])
@pytest.mark.usefixtures("prepared_fonts")
def test_geometry_keeps_annotations_and_content(orientation):
    game = generate_game(status='lost', progress=.85, seed=42)
    baseline, reference = render_board(game)
    image, result = render_board(game, classic_bevel_ratio=.19, classic_border_ratio=.09,
                                 classic_border_orientation=orientation)
    assert image.size == baseline.size
    assert result == reference
    assert image.tobytes() != baseline.tobytes()
    states = np.asarray(result['cell_states'])
    assert (states == CellState.FLAG).any()
    assert (states == CellState.MINE).any()
    assert ((states >= 1) & (states <= 8)).any()
    # The center of each content tile is unaffected by changing edge geometry.
    for row, column in np.argwhere((states == CellState.FLAG) | (states == CellState.MINE) |
                                   ((states >= 1) & (states <= 8))):
        x, y, _, _ = result['cell_boxes'][row][column]
        assert np.array_equal(np.asarray(image)[y+12:y+20, x+12:x+20],
                              np.asarray(baseline)[y+12:y+20, x+12:x+20])


@pytest.mark.parametrize('options', [
    {'classic_bevel_ratio': .06, 'classic_border_ratio': .02, 'classic_border_orientation': 'top_left'},
    {'classic_bevel_ratio': .19, 'classic_border_ratio': .09, 'classic_border_orientation': 'bottom_right'},
])
def test_schema_accepts_geometry(options):
    appearance = GameAppearance(**options)
    for key, value in options.items():
        assert getattr(appearance, key) == value


@pytest.mark.parametrize('options', [
    {'classic_bevel_ratio': -.01}, {'classic_bevel_ratio': .5},
    {'classic_border_ratio': -.01}, {'classic_border_ratio': 1.01},
    {'classic_border_orientation': 'left'},
])
def test_invalid_geometry_is_rejected(options):
    with pytest.raises(ValidationError):
        GameAppearance(**options)
    with pytest.raises(ValueError):
        render_board(generate_game(), **options)


@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwards_classic_geometry():
    from synthetic_scenes.render import render_scene

    content = {'rows': 4, 'columns': 5, 'mine_count': 3, 'status': 'active',
               'progress': .4, 'seed': 42, 'appearance': {'style': 'classic'}}
    request = {'mode': 'grid', 'seed': 42, 'windows': [{'type': 'minesweeper', 'content': content}]}
    baseline, _, original = render_scene(request, details=('cell',))
    content['appearance'].update(classic_bevel_ratio=.19, classic_border_ratio=.09,
                                 classic_border_orientation='bottom_right')
    image, resolved, result = render_scene(request, details=('scene', 'cell'))
    assert image.tobytes() != baseline.tobytes()
    assert image.size == baseline.size
    assert result['boards'][0]['cell_boxes'] == original['boards'][0]['cell_boxes']
    appearance = resolved['windows'][0]['content']['appearance']
    assert appearance['classic_bevel_ratio'] == .19
    assert appearance['classic_border_ratio'] == .09
    assert appearance['classic_border_orientation'] == 'bottom_right'


@pytest.mark.parametrize('style', ['windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.usefixtures("prepared_fonts")
def test_classic_geometry_does_not_change_other_styles(style):
    game = generate_game(status='active', progress=.4, seed=42)
    baseline, reference = render_board(game, style=style)
    image, result = render_board(game, style=style, classic_bevel_ratio=.19,
                                 classic_border_ratio=.09, classic_border_orientation='bottom_right')
    assert image.tobytes() == baseline.tobytes()
    assert result == reference
