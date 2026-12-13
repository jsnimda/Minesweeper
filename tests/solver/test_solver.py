import pytest

from minesweeper.solver.board import Board
from minesweeper.solver.constraints import build_constraints
from minesweeper.solver.propagation import deduce


def test_corner_constraints_and_basic_deductions():
    board = Board([[1, -2, -1], [-1, -1, 1]])
    constraints = build_constraints(board)
    assert constraints[0].cells == frozenset({(1, 0), (1, 1)})
    assert constraints[0].mines == 0
    result = deduce(board)
    assert result.safe == ((0, 2), (1, 0), (1, 1))
    assert result.mines == result.unresolved == result.contradictions == ()


def test_chained_deductions_on_rectangular_board():
    result = deduce(Board([[0, -1, 1, -1, 1]]))
    assert result.safe == ((0, 1),)
    assert result.mines == ((0, 3),)
    assert result.unresolved == result.contradictions == ()


def test_edge_constraint_counts_neighbors():
    constraint = build_constraints(Board([[-1, 2, -1], [-2, -1, -1]]))[0]
    assert constraint.clue == (0, 1)
    assert constraint.cells == frozenset({(0, 0), (0, 2), (1, 1), (1, 2)})
    assert constraint.mines == 1


@pytest.mark.parametrize(("total", "safe", "mines"), [
    (1, ((0, 1), (0, 2)), ()),
    (3, (), ((0, 1), (0, 2))),
])
def test_global_count(total, safe, mines):
    result = deduce(Board([[-2, -1, -1]], total))
    assert (result.safe, result.mines, result.unresolved, result.contradictions) == (safe, mines, (), ())


def test_local_deduction_triggers_global_deduction():
    result = deduce(Board([[1, -1, -1, -1]], total_mines=1))
    assert result.mines == ((0, 1),)
    assert result.safe == ((0, 2), (0, 3))


@pytest.mark.parametrize("board", [
    Board([[0, -2, -1]]),
    Board([[2, -1]]),
    Board([[-2, -1]], total_mines=0),
    Board([[0, -1, 1]]),
    Board([[1, -1, -1]], total_mines=0),
])
def test_contradictions_never_return_actions(board):
    result = deduce(board)
    assert result.contradictions
    assert result.safe == result.mines == ()
    assert result.unresolved == tuple((r, c) for r, row in enumerate(board.cells)
                                      for c, value in enumerate(row) if value == -1)


def test_unresolved_and_input_immutability():
    cells = [[1, -1, -1], [-1, -1, -1]]
    board = Board(cells)
    cells[0][0] = 8
    result = deduce(board)
    assert board.cells[0][0] == 1
    assert result.unresolved == ((0, 1), (0, 2), (1, 0), (1, 1), (1, 2))
    assert result.safe == result.mines == result.contradictions == ()
    with pytest.raises(AttributeError):
        board.cells = ()


@pytest.mark.parametrize("cells,total", [
    ([], None), ([[]], None), ([[0], [0, 1]], None),
    ([[9]], None), ([[-3]], None), ([[True]], None), ([[0.0]], None),
    ([[0]], -1), ([[0]], 2), ([[0]], True),
])
def test_invalid_input(cells, total):
    with pytest.raises(ValueError):
        Board(cells, total)
