from random import Random

import numpy as np
import pytest
from synthetic_scenes.minesweeper import board as module
from synthetic_scenes.sampling.policies.gameplay import GameplayOptions
from synthetic_scenes.minesweeper.board import generate_game, get_visible_cells, reveal_region, CellState


@pytest.mark.parametrize('position', [(-1, 0), (0, -1), (2, 0), (0, 3)])
def test_reveal_region_rejects_outside_coordinates(position):
    with pytest.raises(ValueError, match='Reveal coordinates outside board'):
        reveal_region(np.zeros((2, 3), dtype=np.int8), *position)

@pytest.mark.parametrize('number',range(1,9))
def test_target(number):
    for seed in range(10):
        g=generate_game(rows=16,columns=16,mine_count=40,status='active',progress=.4,mode='targeted',target_number=number,seed=seed)
        p=g['target_position']
        assert get_visible_cells(g)[p]==number
        assert np.count_nonzero(g['board']==-1)==40
        assert not np.any(g['revealed'] & (g['board']==-1))
        assert not np.any(g['revealed'] & g['flags'])
        for r,c in np.argwhere(g['board']>=0):
            assert g['board'][r,c]==np.count_nonzero(g['board'][max(0,r-1):r+2,max(0,c-1):c+2]==-1)

def test_new():
    assert np.all(get_visible_cells(generate_game())==CellState.HIDDEN)

def test_won():
    g=generate_game(status='won')
    assert np.all(get_visible_cells(g)[g['board']==-1]==CellState.FLAG)

def test_lost():
    g=generate_game(status='lost',progress=.5)
    assert get_visible_cells(g)[g['triggered_mine']]==CellState.EXPLODED_MINE


def test_low_density_flood_win_is_not_truncated(monkeypatch):
    from synthetic_scenes.minesweeper import board as module
    original = module._reveal
    calls = []
    def reveal(board, revealed, start):
        result = original(board, revealed, start)
        calls.append(len(result))
        return result
    monkeypatch.setattr(module, '_reveal', reveal)
    game = generate_game(rows=9, columns=9, mine_count=1, status='active', progress=.95,
                         seed=0, question_mark_count=1)
    assert game['status'] == 'won'
    assert calls == [80]
    assert np.array_equal(game['revealed'], game['board'] != -1)
    assert np.array_equal(game['flags'], game['board'] == -1)
    assert not game.get('question_marks', np.zeros((9, 9))).any()


def test_active_and_lost_statuses():
    active = generate_game(rows=9, columns=9, mine_count=25, status='active', progress=.05, seed=2)
    assert active['status'] == 'active'
    assert 0 < active['revealed'].sum() < 56
    lost = generate_game(rows=9, columns=9, mine_count=20, status='lost', progress=.95, seed=1)
    assert lost['status'] == 'lost' and lost['triggered_mine'] is not None
    assert get_visible_cells(lost)[lost['triggered_mine']] == CellState.EXPLODED_MINE


def test_starting_marker_uniform_on_safe_cells_and_counter_neutral():
    from synthetic_scenes.render import _counter

    hits = np.zeros((9, 9), dtype=int)
    for seed in range(1000):
        game = generate_game(seed=seed, gameplay_options={"starting_marker_probability": 1})
        mask = game["starting_markers"]
        assert mask.sum() == 1 and not np.any(mask & (game["board"] == -1))
        assert _counter(game) == 10 and not game["flags"].any()
        assert np.all(get_visible_cells(game) == CellState.HIDDEN)
        hits += mask
    assert hits.min() > 2 and hits.max() < 30
    for status in ("active", "lost", "won"):
        game = generate_game(status=status, progress=.4, gameplay_options={"starting_marker_probability": 1})
        assert not game["starting_markers"].any()


def test_frontier_includes_diagonals_and_excludes_revealed_and_zero_neighbors():
    board = np.zeros((5, 5), dtype=np.int8)
    board[1, 1] = 1
    revealed = np.zeros_like(board, dtype=bool)
    revealed[1, 1] = revealed[2, 2] = True
    expected = np.zeros_like(revealed)
    expected[:3, :3] = True
    expected[revealed] = False
    np.testing.assert_array_equal(module._frontier(board, revealed), expected)


@pytest.mark.parametrize("remote", [0, 1])
def test_incremental_frontier_and_fallback(monkeypatch, remote):
    board = module.generate_minefield(12, 14, 24, Random(6))
    original = module._reveal
    clicks = []

    def observe(board, revealed, click):
        near = module._frontier(board, revealed) & (board != -1)
        far = ~near & ~revealed & (board != -1)
        preferred = far if remote else near
        assert (preferred if preferred.any() else near | far)[click]
        added = original(board, revealed, click)
        clicks.append(len(added))
        return added

    monkeypatch.setattr(module, "_reveal", observe)
    result = module.simulate_progress(board, 1., Random(3), remote_click_probability=remote)
    assert np.array_equal(result, board != -1)
    assert 1 in clicks and max(clicks) > 1


def test_first_click_uniform_for_one_fixed_field(monkeypatch):
    board = module.generate_minefield(9, 9, 10, Random(4))
    hits = np.zeros_like(board, dtype=int)
    original = module._reveal

    def observe(board, revealed, click):
        hits[click] += 1
        return original(board, revealed, click)

    monkeypatch.setattr(module, "_reveal", observe)
    for seed in range(2000):
        module.simulate_progress(board, .001, Random(seed))
    assert hits[board == -1].sum() == 0
    assert hits[board == 0].sum() / 2000 == pytest.approx(np.mean(board[board != -1] == 0), abs=.035)


@pytest.mark.parametrize("status", ["active", "lost"])
def test_marking_conversions_and_counter(status):
    from synthetic_scenes.render import _counter

    options = GameplayOptions(no_flag_probability=0, flag_rate_range=(1, 1),
                              wrong_flag_probability=1, wrong_flag_ratio_range=(.25, .25),
                              question_mark_probability=1, question_mark_ratio_range=(.25, .25))
    args = dict(rows=16, columns=30, mine_count=99, status=status, progress=.5,
                seed=11, gameplay_options=options)
    game = generate_game(**args)
    again = generate_game(**args)
    for key in ("revealed", "board", "flags", "question_marks"):
        np.testing.assert_array_equal(game[key], again[key])
    flags, marks = game["flags"], game["question_marks"]
    wrong = flags & (game["board"] != -1)
    count = round((99 - (status == "lost")) * .5)
    assert not np.any((flags | marks) & game["revealed"]) and not np.any(flags & marks)
    assert np.all(game["board"][marks] == -1)
    assert marks.sum() == wrong.sum() == round(count * .25)
    assert flags.sum() + marks.sum() == count
    assert _counter(game) == 99 - flags.sum()
    visible = get_visible_cells(game)
    if status == "lost":
        assert not (flags | marks)[game["triggered_mine"]]
        assert np.all(visible[wrong] == CellState.WRONG_FLAG)
        assert np.all(visible[marks] == CellState.MINE)
    else:
        assert np.all(visible[wrong] == CellState.FLAG)
        assert np.all(visible[marks] == CellState.QUESTION_MARK)
    unmarked = generate_game(**{**args, "gameplay_options": GameplayOptions(no_flag_probability=1)})
    assert not unmarked["flags"].any() and "question_marks" not in unmarked


@pytest.mark.parametrize("remote", [0, 1])
def test_flag_spatial_preference_and_exhaustion(remote):
    board = np.array([[1, -1, 1, 1, -1, 1, 1, -1, 1]])
    revealed = np.zeros_like(board, dtype=bool)
    revealed[0, 0] = True
    options = GameplayOptions(no_flag_probability=0, flag_rate_range=(1, 1),
                              remote_flag_probability=remote, wrong_flag_probability=0,
                              question_mark_probability=0)
    flags, _ = module._mark(board, revealed, None, .4, Random(3), options)
    assert flags.sum() == 1 and flags[0, 1] == (remote == 0)
    revealed[:] = board != -1
    revealed[0, 0] = False
    options = GameplayOptions(no_flag_probability=0, flag_rate_range=(1, 1),
                              wrong_flag_probability=1, wrong_flag_ratio_range=(1, 1),
                              question_mark_probability=0)
    flags, _ = module._mark(board, revealed, None, 1., Random(3), options)
    assert flags.sum() == 3 and flags[0, 0]
