import pytest

from minesweeper.solver.analysis import AnalysisStatus, Consistency, analyze_board
from minesweeper.solver.board import Board
from minesweeper.solver.deduction import DeductionStatus


CELLS = [[-1, -1, -1, 0, 1, -1, 1],
         [-1, -1, 1, 1, 2, -1, -1],
         [-1, -1, 2, 1, -2, -1, 1],
         [1, -1, -1, -1, -1, 1, -1]]


def test_combined_component_deductions_without_total_and_immutability():
    source = [row[:] for row in CELLS]
    board = Board(source)
    result = analyze_board(board)
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.CONSISTENT
    assert len(result.components) == 2
    assert result.safe == ((0, 1), (0, 2), (0, 5), (1, 6), (2, 0), (2, 1),
                           (2, 5), (3, 2), (3, 3), (3, 4), (3, 6))
    assert result.mines == ((1, 1), (1, 5), (3, 1))
    assert result.unresolved == ((0, 0), (1, 0))
    assert result.nodes == sum(c.nodes for c in result.components)
    assert result.search_calls == sum(c.search_calls for c in result.components)
    assert source == CELLS and board.cells == tuple(map(tuple, CELLS))
    assert result == analyze_board(board)


def test_global_count_propagates_after_component_proofs():
    result = analyze_board(Board(CELLS, total_mines=6))
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.CONSISTENT
    assert result.unresolved == ()
    assert result.mines == ((0, 0), (1, 0), (1, 1), (1, 5), (3, 1))


def test_total_mine_count_consistency_remains_unknown_after_complete_local_pass():
    result = analyze_board(Board([[-1, 1, -1, -1, 1, -1]], total_mines=1))
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.UNKNOWN
    assert result.contradictions == ()


def test_per_component_budget_continues_after_exhaustion():
    board = Board([list(reversed(row)) for row in CELLS])
    result = analyze_board(board, node_budget=3)
    assert result.status == AnalysisStatus.BUDGET_EXHAUSTED
    assert result.consistency == Consistency.UNKNOWN
    assert [s.status for s in result.components] == [DeductionStatus.BUDGET_EXHAUSTED,
                                                      DeductionStatus.COMPLETE]
    assert all(s.nodes <= 3 for s in result.components)
    assert (1, 5) in result.mines
    assert result.safe and result.unresolved


@pytest.mark.parametrize('board', [
    Board([[0, -1, 1]]),
    Board([[-1, -1, 2, -1], [-1, 1, 1, -1], [-1, -1, -1, -1]]),
    Board(CELLS, total_mines=7),
])
def test_contradiction_suppresses_all_actions(board):
    result = analyze_board(board)
    assert result.status == AnalysisStatus.CONTRADICTORY
    assert result.consistency == Consistency.CONTRADICTORY
    assert result.contradictions
    assert result.safe == result.mines == ()
    assert result.unresolved == tuple((r, c) for r, row in enumerate(board.cells)
                                      for c, value in enumerate(row) if value == -1)


def test_unknown_only_and_no_components():
    result = analyze_board(Board([[-1, -1]]))
    assert result.unresolved == ((0, 0), (0, 1))
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.CONSISTENT
    assert result.nodes == result.search_calls == 0
    assert analyze_board(Board([[-1, -1]], 1)).consistency == Consistency.UNKNOWN


@pytest.mark.parametrize('budget', [-1, True, 0.5])
def test_invalid_budget_even_without_components(budget):
    with pytest.raises(ValueError):
        analyze_board(Board([[-1]]), budget)
