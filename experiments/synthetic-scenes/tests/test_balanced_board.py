import random

import numpy as np
import pytest

from synthetic_scenes.minesweeper.board import (
    CellState, _balanced_minefield, _balanced_reveal, _neighbor_counts, generate_balanced_game,
    get_visible_cells, reveal_region,
)


@pytest.mark.parametrize("rows,columns,mines", [
    (1, 1, 0), (1, 8, 1), (2, 2, 3), (3, 7, 0),
    (3, 7, 20), (9, 9, 10), (9, 9, 70),
])
def test_mine_budget_and_adjacent_counts(rows, columns, mines):
    board = _balanced_minefield(rows, columns, mines, random.Random(17))
    assert np.count_nonzero(board == -1) == mines
    for r, c in np.argwhere(board != -1):
        assert board[r, c] == np.count_nonzero(
            board[max(0, r-1):r+2, max(0, c-1):c+2] == -1
        )


def test_target_neighborhoods_remain_compatible():
    class RecordingRandom(random.Random):
        def __init__(self):
            super().__init__(31)
            self.targets = []
            self.digits = []
            self.committed_mines = set()
            self.expect_digit = True

        def choice(self, seq):
            value = super().choice(seq)
            if self.expect_digit:
                # Recompute provisional occurrences independently at each tie.
                counts = [0] * 9
                for p in range(81):
                    if p in self.committed_mines:
                        continue
                    r, c = divmod(p, 9)
                    d = sum(abs(divmod(q, 9)[0] - r) <= 1 and
                            abs(divmod(q, 9)[1] - c) <= 1
                            for q in self.committed_mines)
                    counts[d] += 1
                assert len({counts[d] for d in seq}) == 1
                assert all(5 <= d <= 8 for d in seq)
                self.digits.append(value)
            else:
                self.targets.append(value)
            self.expect_digit = not self.expect_digit
            return value

        def sample(self, population, k, *, counts=None):
            chosen = super().sample(population, k, counts=counts)
            self.committed_mines.update(chosen)
            return chosen

    rng = RecordingRandom()
    board = _balanced_minefield(9, 9, 20, rng)
    assert rng.targets
    assert len(rng.targets) == len(set(rng.targets))
    assert all(board[divmod(p, 9)] == d for p, d in zip(rng.targets, rng.digits))


def test_initial_ties_choose_different_rare_digits():
    class FirstChoice(random.Random):
        first = None
        def choice(self, seq):
            value = super().choice(seq)
            if self.first is None:
                assert set(seq) == {5, 6, 7, 8}
                self.first = value
            return value
    choices = set()
    for seed in range(12):
        rng = FirstChoice(seed)
        _balanced_minefield(9, 9, 40, rng)
        choices.add(rng.first)
    assert len(choices) > 1


def test_neighbor_counts_do_not_wrap_at_edges():
    mines = np.zeros((3, 4), dtype=bool)
    mines[0, 0] = True
    expected = np.array([[0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]])
    assert np.array_equal(_neighbor_counts(mines), expected)


@pytest.mark.parametrize("status,progress,mines", [
    ("new", 0, 10), ("active", .4, 10), ("won", 1, 10), ("lost", .4, 10),
])
def test_states_and_determinism(status, progress, mines):
    args = dict(status=status, progress=progress, mine_count=mines, seed=8)
    game = generate_balanced_game(**args)
    again = generate_balanced_game(**args)
    for key in ("board", "revealed", "flags", "question_marks"):
        assert np.array_equal(game[key], again[key])
    visible = get_visible_cells(game)
    assert not np.any(game["revealed"] & (game["board"] == -1))
    assert not np.any(game["revealed"] & (game["flags"] | game["question_marks"]))
    assert not np.any(game["flags"] & game["question_marks"])
    if status == "new":
        assert np.all(visible == CellState.HIDDEN)
    elif status == "won":
        assert np.all(game["revealed"] == (game["board"] != -1))
        assert np.all(game["flags"] == (game["board"] == -1))
    elif status == "active":
        assert np.all(game["board"][game["flags"]] == -1)
        assert 0 < game["revealed"].sum() < (game["board"] != -1).sum()
        counts = [np.count_nonzero(visible == state) for state in
                  (CellState.HIDDEN, CellState.FLAG, CellState.QUESTION_MARK)]
        n, m = sum(counts), mines
        optimal = min(max(n-f-q, f, q) - min(n-f-q, f, q)
                      for f in range(m+1) for q in range(n-f+1))
        assert max(counts) - min(counts) == optimal
    else:
        assert np.count_nonzero(visible == CellState.EXPLODED_MINE) == 1
        assert visible[game["triggered_mine"]] == CellState.EXPLODED_MINE
        mine_counts = [np.count_nonzero(visible == state) for state in (CellState.FLAG, CellState.MINE)]
        assert abs(mine_counts[0] - mine_counts[1]) <= 1
        safe_counts = [np.count_nonzero(visible == state) for state in
                       (CellState.HIDDEN, CellState.WRONG_FLAG, CellState.QUESTION_MARK)]
        assert max(safe_counts) - min(safe_counts) <= 1


def test_reveal_selects_underrepresented_classes():
    board = np.array([[1, 1, 2, 2, 3, -1]], dtype=np.int8)
    revealed = _balanced_reveal(board, .6, random.Random(2))
    assert revealed.sum() == 3
    assert set(board[revealed]) == {1, 2, 3}


def test_numbered_reveals_do_not_flood(monkeypatch):
    def forbidden(*args):
        raise AssertionError("numbered cells must not flood")
    monkeypatch.setattr("synthetic_scenes.minesweeper.board.reveal_region", forbidden)
    board = np.array([[0, 1, -1, 2, 2, -1]], dtype=np.int8)
    revealed = _balanced_reveal(board, .5, random.Random(0))
    assert revealed.sum() == 2
    assert set(board[revealed]) == {1, 2}


def test_empty_fallback_can_overshoot_progress(monkeypatch):
    calls = []
    def counting_reveal(board, row, column):
        calls.append((row, column))
        return reveal_region(board, row, column)
    monkeypatch.setattr("synthetic_scenes.minesweeper.board.reveal_region", counting_reveal)
    board = np.array([[0, 0, 1, -1, 1, 0, 0]], dtype=np.int8)
    # Two numbered cells are revealed first; either empty region adds two
    # cells, overshooting the target of three without completing the game.
    revealed = _balanced_reveal(board, .5, random.Random(0))
    assert revealed.sum() == 4
    assert len(calls) == 1
    assert np.count_nonzero(revealed & (board == 0)) == 2


def test_empty_fallback_cannot_complete_game():
    board = np.array([[0, 0, 1, -1]], dtype=np.int8)
    revealed = _balanced_reveal(board, 1.0, random.Random(0))
    assert revealed.sum() == 1
    assert revealed[0, 2]


def test_invalid_and_unfinishable_active_games():
    with pytest.raises(ValueError):
        generate_balanced_game(1, 1, 0, status="active", progress=.5)
    with pytest.raises(ValueError):
        generate_balanced_game(2, 2, 0, status="lost")


def test_edge_feasibility_with_only_one_safe_cell():
    # Only the middle cells have five neighbors on a 2 x 3 board.
    board = _balanced_minefield(2, 3, 5, random.Random(7))
    safe = np.argwhere(board != -1)
    assert len(safe) == 1
    assert tuple(safe[0]) in {(0, 1), (1, 1)}
    assert board[tuple(safe[0])] == 5


def test_incremental_reveal_balances_repeated_classes(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("revealing numbered cells should not recount the board")
    monkeypatch.setattr(np, "bincount", forbidden)
    board = np.array([[1, 1, 1, 2, 2, 2, 3, 3, 3, -1]], dtype=np.int8)
    revealed = _balanced_reveal(board, 2 / 3, random.Random(11))
    assert int(revealed.sum()) == 6
    assert [int(np.count_nonzero(board[revealed] == d)) for d in (1, 2, 3)] == [2, 2, 2]


def test_generate_game_balanced_dispatch_matches_direct_generation():
    from synthetic_scenes.minesweeper.board import generate_game

    args = dict(rows=9, columns=9, mine_count=10, status="active", progress=.4,
                seed=123, elapsed_seconds=50)
    direct = generate_balanced_game(**args)
    dispatched = generate_game(**args, mode="balanced")
    for key in ("board", "revealed", "flags", "question_marks"):
        assert np.array_equal(direct[key], dispatched[key])
    assert dispatched["generation_mode"] == "balanced"
    assert np.count_nonzero(dispatched["board"] == -1) == args["mine_count"]
    assert direct["triggered_mine"] == dispatched["triggered_mine"]


@pytest.mark.parametrize("kwargs", [{"target_number": 3}, {"question_mark_count": 1}])
def test_balanced_dispatch_rejects_incompatible_arguments(kwargs):
    from synthetic_scenes.minesweeper.board import generate_game

    with pytest.raises(ValueError):
        generate_game(status="active", progress=.4, mode="balanced", **kwargs)
