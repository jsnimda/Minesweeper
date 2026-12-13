from fractions import Fraction

import pytest

from minesweeper.solver.analysis import (AnalysisMethod, AnalysisMode, AnalysisStatus,
                                         Consistency, analyze_board)
from minesweeper.solver.board import Board


def test_default_and_explicit_deduction_are_identical():
    board = Board([[-1, 1, -1]])
    result = analyze_board(board)
    assert result == analyze_board(board, mode='deduction')
    assert result.mode == AnalysisMode.DEDUCTION
    assert result.method == AnalysisMethod.DEDUCTION
    assert result.probabilities is None


def test_probability_without_total_and_unconstrained_cells():
    board = Board([[-1, 1, -1, -1, -1]])
    result = analyze_board(board, mode='probability')
    assert result.mode == AnalysisMode.PROBABILITY
    assert result.method == AnalysisMethod.LOCAL_PROBABILITY
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.CONSISTENT
    assert result.probabilities == (((0, 0), Fraction(1, 2)), ((0, 2), Fraction(1, 2)),
                                    ((0, 3), None), ((0, 4), None))
    assert len(result.counting) == 1 and result.search_calls == 1
    assert board.cells == ((-1, 1, -1, -1, -1),)


def test_global_weighting_and_forced_cells():
    board = Board([[-1, 1, -1, -1, -1]], total_mines=1)
    result = analyze_board(board, mode='probability')
    assert result.method == AnalysisMethod.GLOBAL_PROBABILITY
    assert result.status == AnalysisStatus.COMPLETE
    assert result.consistency == Consistency.CONSISTENT
    assert result.probabilities == (((0, 0), Fraction(1, 2)), ((0, 2), Fraction(1, 2)),
                                    ((0, 3), Fraction(0)), ((0, 4), Fraction(0)))
    assert result.safe == ((0, 3), (0, 4))
    assert result.unresolved == ((0, 0), (0, 2))


def test_confirmed_and_basic_deduced_mines_are_subtracted():
    board = Board([[-2, 1, -1, -1, -1]], total_mines=2)
    result = analyze_board(board, mode='probability')
    assert result.safe == ((0, 2),)
    assert result.probabilities == (((0, 2), Fraction(0)), ((0, 3), Fraction(1, 2)),
                                    ((0, 4), Fraction(1, 2)))
    board = Board([[1, -1, -1, -1]], total_mines=2)
    result = analyze_board(board, mode='probability')
    assert result.mines == ((0, 1),)
    assert result.probabilities == (((0, 1), Fraction(1)), ((0, 2), Fraction(1, 2)),
                                    ((0, 3), Fraction(1, 2)))


def test_auto_stops_on_basic_safe():
    result = analyze_board(Board([[0, -1, -1]]), mode='auto')
    assert result.mode == AnalysisMode.AUTO and result.method == AnalysisMethod.BASIC
    assert result.safe == ((0, 1),)
    assert result.nodes == 0 and result.probabilities is None


def test_auto_stops_on_csp_safe():
    board = Board([[-1, 3, -1, 3, -1], [-1, -1, -1, -1, 1], [-1, 4, -1, -1, -1]])
    result = analyze_board(board, mode='auto')
    assert result.method == AnalysisMethod.DEDUCTION
    assert result.safe == ((0, 0), (2, 3), (2, 4))
    assert result.search_calls > 0 and not result.counting


def test_auto_falls_back_to_probability_with_independent_budgets():
    board = Board([[-1, 1, -1]])
    result = analyze_board(board, node_budget=3, mode='auto')
    assert result.method == AnalysisMethod.LOCAL_PROBABILITY
    assert result.status == AnalysisStatus.COMPLETE
    assert result.nodes > 3
    assert result.probabilities == (((0, 0), Fraction(1, 2)), ((0, 2), Fraction(1, 2)))
    assert result.components and result.counting
    global_result = analyze_board(Board([[-1, -1]], 1), mode='auto')
    assert global_result.method == AnalysisMethod.GLOBAL_PROBABILITY
    assert global_result.probabilities == (((0, 0), Fraction(1, 2)), ((0, 1), Fraction(1, 2)))


def test_incomplete_counts_retain_basic_deductions_and_unknown_probabilities():
    board = Board([[0, -1, -1, 1, -1]])
    result = analyze_board(board, node_budget=0, mode='probability')
    assert result.status == AnalysisStatus.BUDGET_EXHAUSTED
    assert result.consistency == Consistency.UNKNOWN
    assert result.safe == ((0, 1),)
    assert dict(result.probabilities)[(0, 1)] == 0
    assert dict(result.probabilities)[(0, 2)] is None
    global_result = analyze_board(Board([[0, -1, -1, 1, -1]], 1), 0, 'probability')
    assert global_result.status == AnalysisStatus.BUDGET_EXHAUSTED
    assert global_result.safe == ((0, 1),)
    assert dict(global_result.probabilities)[(0, 2)] is None


def test_global_contradiction_suppresses_basic_actions():
    board = Board([[0, -1, -1, 1, -1, -1, 1, -1]], total_mines=1)
    result = analyze_board(board, mode='probability')
    assert result.status == AnalysisStatus.CONTRADICTORY
    assert result.consistency == Consistency.CONTRADICTORY
    assert result.safe == result.mines == ()
    assert result.probabilities is None


def test_invalid_mode():
    with pytest.raises(ValueError):
        analyze_board(Board([[-1]]), mode='guess')
