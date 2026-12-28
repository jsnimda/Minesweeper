import numpy as np
import pytest

from synthetic_scenes.minesweeper.board import CellState, generate_game, get_visible_cells


def test_canonical_ids_preserve_existing_indices():
    assert {state.name: int(state) for state in CellState} == {
        'REVEALED_EMPTY': 0, 'ONE': 1, 'TWO': 2, 'THREE': 3, 'FOUR': 4,
        'FIVE': 5, 'SIX': 6, 'SEVEN': 7, 'EIGHT': 8, 'HIDDEN': 9, 'FLAG': 10,
        'MINE': 11, 'EXPLODED_MINE': 12, 'WRONG_FLAG': 13, 'QUESTION_MARK': 14, 'FLAG_ON_MINE': 15,
    }


@pytest.mark.parametrize('status', ['active', 'lost'])
def test_generation_only_adds_markers_to_eligible_cells(status):
    settings = dict(status=status, progress=.4, seed=42, mode='targeted', target_number=8)
    baseline = generate_game(**settings)
    disabled = generate_game(**settings, question_mark_count=0)
    marked = generate_game(**settings, question_mark_count=1)
    repeat = generate_game(**settings, question_mark_count=1)

    assert disabled.keys() == baseline.keys() == marked.keys() - {'question_marks'}
    for key, expected in baseline.items():
        np.testing.assert_equal(disabled[key], expected)
        np.testing.assert_equal(marked[key], expected)

    markers = marked['question_marks']
    assert markers.dtype == np.bool_
    assert markers.sum() == 1
    assert not np.any(markers & (marked['revealed'] | marked['flags']))
    np.testing.assert_array_equal(markers, repeat['question_marks'])
    expected = get_visible_cells(baseline)
    assert np.all(expected[markers] == CellState.HIDDEN)
    expected[markers] = CellState.QUESTION_MARK
    np.testing.assert_array_equal(get_visible_cells(marked), expected)


def test_game_over_precedence_for_existing_markers_and_flags():
    game = {
        'board': np.array([[-1, 2, -1, 2, -1, 1, 0]], dtype=np.int8),
        'revealed': np.array([[False, False, False, False, False, True, False]]),
        'flags': np.array([[False, False, False, False, True, False, True]]),
        'question_marks': np.array([[True, True, True, False, False, False, False]]),
        'status': 'active',
        'triggered_mine': None,
    }
    np.testing.assert_array_equal(get_visible_cells(game), [[
        CellState.QUESTION_MARK, CellState.QUESTION_MARK, CellState.QUESTION_MARK,
        CellState.HIDDEN, CellState.FLAG, CellState.ONE, CellState.FLAG,
    ]])
    lost = {**game, 'status': 'lost', 'triggered_mine': (0, 0)}
    np.testing.assert_array_equal(get_visible_cells(lost), [[
        CellState.EXPLODED_MINE, CellState.QUESTION_MARK, CellState.MINE,
        CellState.HIDDEN, CellState.FLAG, CellState.ONE, CellState.WRONG_FLAG,
    ]])
    np.testing.assert_array_equal(game['board'], [[-1, 2, -1, 2, -1, 1, 0]])


@pytest.mark.parametrize('key', ['revealed', 'flags'])
def test_marker_mask_rejects_overlapping_cells(key):
    game = generate_game(status='active', progress=.4)
    mask = np.zeros_like(game['revealed'])
    mask[0, 0] = True
    game[key][0, 0] = True
    with pytest.raises(ValueError, match='overlap'):
        get_visible_cells({**game, 'question_marks': mask})


@pytest.mark.parametrize('mask', [[[True]], np.ones((9, 9), dtype=np.uint8)])
def test_marker_mask_requires_boolean_values_and_board_shape(mask):
    game = generate_game(status='active', progress=.4)
    with pytest.raises(ValueError, match='boolean mask'):
        get_visible_cells({**game, 'question_marks': mask})


@pytest.mark.parametrize('status', ['new', 'won'])
def test_new_and_won_games_reject_markers(status):
    with pytest.raises(ValueError, match='active or lost'):
        generate_game(status=status, question_mark_count=1)
    game = generate_game(status=status)
    with pytest.raises(ValueError, match='active or lost'):
        get_visible_cells({**game, 'question_marks': np.ones((9, 9), dtype=bool)})


@pytest.mark.parametrize('count', [-1, 1.0, True])
def test_question_mark_count_must_be_a_nonnegative_integer(count):
    with pytest.raises(ValueError, match='nonnegative integer'):
        generate_game(status='active', progress=.4, question_mark_count=count)


def test_infeasible_question_mark_count_is_rejected():
    with pytest.raises(ValueError, match='Not enough covered'):
        generate_game(status='active', progress=.4, question_mark_count=82)


@pytest.mark.parametrize("status", ["active", "lost"])
def test_best_effort_marker_limits(status):
    settings = {"status": status, "progress": 0.4, "seed": 42}
    baseline = generate_game(**settings)
    eligible = ~baseline["revealed"] & ~baseline["flags"]
    if status == "lost":
        eligible &= baseline["board"] != -1
    available = int(eligible.sum())
    assert available > 1
    for limit in (1, available + 1):
        game = generate_game(**settings, question_mark_limit=limit)
        repeat = generate_game(**settings, question_mark_limit=limit)
        markers = game["question_marks"]
        assert int(markers.sum()) == min(limit, available)
        assert np.all(eligible[markers])
        np.testing.assert_array_equal(markers, repeat["question_marks"])


def test_best_effort_with_no_eligible_cells(monkeypatch):
    monkeypatch.setattr("synthetic_scenes.minesweeper.board.simulate_progress",
                        lambda board, progress, rng, **kwargs: board != -1)
    game = generate_game(status="lost", progress=0.4, question_mark_limit=3)
    assert game["status"] == "won"
    assert "question_marks" not in game


@pytest.mark.parametrize("value", [-1, 1.0, True])
def test_invalid_marker_limit(value):
    with pytest.raises(ValueError, match="question_mark_limit"):
        generate_game(status="active", progress=0.4, question_mark_limit=value)


def test_marker_requests_are_mutually_exclusive_and_balanced_rejects_them():
    with pytest.raises(ValueError, match="mutually exclusive"):
        generate_game(status="active", progress=0.4, question_mark_count=1, question_mark_limit=1)
    with pytest.raises(ValueError, match="Unknown generation mode"):
        generate_game(status="active", progress=0.4, mode="balanced", question_mark_limit=1)
