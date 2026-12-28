import json

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState
from synthetic_scenes.minesweeper.renderer import STYLES
from synthetic_scenes.render import render_scene


def _render(style='classic', **changes):
    content = {
        'rows': 9, 'columns': 9, 'mine_count': 10, 'status': 'active',
        'progress': .4, 'seed': 42, 'appearance': {'style': style},
    }
    content.update(changes)
    request = {
        'mode': 'grid', 'seed': 42,
        'windows': [{'type': 'minesweeper', 'content': content}],
    }
    image, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    return image, resolved, annotations['boards'][0]


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('status', ['active', 'lost'])
@pytest.mark.usefixtures("prepared_fonts")
def test_question_mark_changes_only_its_tile_and_preserves_surface(style, status):
    baseline_image, _, baseline = _render(style, status=status)
    image, resolved, marked = _render(style, status=status, question_mark_count=1)
    markers = np.array(marked['cell_states']) == CellState.QUESTION_MARK
    assert markers.sum() == 1
    row, column = np.argwhere(markers)[0]
    assert baseline['cell_states'][row][column] == CellState.HIDDEN
    assert marked['opened_surfaces'] == baseline['opened_surfaces']
    assert marked['opened_surfaces'][row][column] is False
    for key in ('boxes', 'cell_boxes', 'x_edges', 'y_edges'):
        assert marked[key] == baseline[key]

    changed = np.any(np.asarray(image) != np.asarray(baseline_image), axis=2)
    left, top, right, bottom = marked['cell_boxes'][row][column]
    assert changed[top:bottom, left:right].any()
    changed[top:bottom, left:right] = False
    assert not changed.any()

    assert resolved['windows'][0]['content']['question_mark_count'] == 1
    serialized = json.loads(json.dumps(marked))
    assert serialized['cell_states'][row][column] == 14
    assert serialized['question_mark_count'] == 1


@pytest.mark.usefixtures("prepared_fonts")
def test_scene_identity_tracks_markers_and_disabled_render_is_unchanged():
    baseline_image, _, baseline = _render()
    disabled_image, _, disabled = _render(question_mark_count=0)
    image, _, marked = _render(question_mark_count=1)
    repeat_image, _, repeat = _render(question_mark_count=1)
    _, _, restyled = _render('google', question_mark_count=1)

    assert disabled_image.tobytes() == baseline_image.tobytes()
    assert disabled == baseline
    assert marked['board_id'] == baseline['board_id'] == restyled['board_id']
    assert marked['game_state_id'] != baseline['game_state_id']
    assert marked['game_state_id'] == repeat['game_state_id'] == restyled['game_state_id']
    assert image.tobytes() == repeat_image.tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_best_effort_request_and_realized_metadata():
    _, resolved, board = _render(question_mark_limit=1000)
    assert resolved["windows"][0]["content"]["question_mark_limit"] == 1000
    assert board["question_mark_limit"] == 1000
    assert board["question_mark_count"] == int((np.array(board["cell_states"]) == CellState.QUESTION_MARK).sum())
    assert board["question_mark_count"] < 1000


@pytest.mark.parametrize('changes', [
    {'question_mark_count': True},
    {'question_mark_count': -1},
    {'question_mark_count': 1, 'status': 'new', 'progress': 0.0},
    {'question_mark_count': 1, 'status': 'won'},
    {'question_mark_limit': True},
    {'question_mark_limit': -1},
    {'question_mark_limit': 1, 'status': 'new', 'progress': 0.0},
    {'question_mark_limit': 1, 'status': 'won'},
    {'question_mark_limit': 1, 'generation_mode': 'balanced'},
    {'question_mark_limit': 1, 'question_mark_count': 1},
])
def test_invalid_question_mark_scene_requests_fail_schema_validation(changes):
    with pytest.raises(ValidationError, match='question_mark_count|question_mark_limit|question marks|generation_mode'):
        _render(**changes)


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_lost_game_surface_annotations_distinguish_windows7_flags(style):
    _, _, board = _render(style, status='lost', progress=.85, seed=41)
    states = np.asarray(board['cell_states'])
    surfaces = np.asarray(board['opened_surfaces'])
    flags = states == (CellState.FLAG_ON_MINE if style == 'windows7' else CellState.FLAG)
    assert flags.any()
    assert not (states == (CellState.FLAG if style == 'windows7' else CellState.FLAG_ON_MINE)).any()
    assert np.all(surfaces[flags] == (style == 'windows7'))
    for state in (CellState.MINE, CellState.EXPLODED_MINE, CellState.WRONG_FLAG):
        assert (states == state).any()
        assert surfaces[states == state].all()
