import pytest

from minesweeper.solver import analysis
from minesweeper.solver.analysis import AnalysisMethod, analyze_board
from minesweeper.solver.board import Board
from minesweeper.solver.components import Component, ComponentResult
from minesweeper.solver.constraints import build_constraints
from minesweeper.solver.propagation import DeductionResult
from recognition_lab.inspection.component_names import variable_names


@pytest.mark.parametrize('total', [None, 2])
def test_ordered_components_and_shared_constraints(total):
    board = Board([[-1, 1, -1, 1, -1, -1, 1, -1]], total)
    result = analyze_board(board, mode='auto')
    first, second = result.partition
    assert first.variables == ((0, 0), (0, 2), (0, 4))
    assert second.variables == ((0, 5), (0, 7))
    assert first.constraints == build_constraints(board)[:2]
    assert first.constraints[0].cells & first.constraints[1].cells == {(0, 2)}
    assert second.constraints[0].clue == (0, 6)
    assert result.partition == analyze_board(board).partition
    assert [s.variables for s in result.components] == [first.variables, second.variables]
    assert [s.partition_index for s in result.counting] == [0, 1]
    assert [s.model_total for s in result.counting] == [2, 2]
    assert result.counting[0].constraints is first.constraints


def test_basic_return_and_partition_availability():
    assert analyze_board(Board([[0, -1, 1]])).partition is None
    assert analyze_board(Board([[-1, -1]])).partition == ()
    result = analyze_board(Board([[0, -1, -1, 1, -1]]), mode='auto')
    assert result.method == AnalysisMethod.BASIC
    assert len(result.partition) == 1
    assert not result.components and not result.counting


def test_reduced_counting_preserves_distinct_clues():
    board = Board([[-1, 2, -1, -1], [2, -1, -1, -1], [-1, 2, 3, -1]])
    result = analyze_board(board, mode='auto')
    initial, = result.partition
    deduction, = result.components
    count, = result.counting
    assert initial.constraints == build_constraints(board)
    assert deduction.mines == ((1, 3), (2, 0), (2, 3))
    assert count.variables == ((0, 0), (0, 2), (1, 1), (1, 2))
    assert count.model_total == 2
    left, right = count.constraints[-2:]
    assert (left.clue, right.clue) == ((2, 1), (2, 2))
    assert left.cells == right.cells == {(1, 1), (1, 2)}
    assert left.mines == right.mines == 1


def test_basic_substitution_and_exhausted_count():
    board = Board([[0, -1, 1, -1, -1], [-1, -1, -1, -1, -1]])
    result = analyze_board(board, 0, 'probability')
    component, = result.partition
    constraint, = component.constraints
    assert constraint.clue == (0, 2)
    assert constraint.cells == {(0, 3), (1, 2), (1, 3)}
    assert constraint.cells < build_constraints(board)[1].cells
    assert result.counting[0].status == 'budget_exhausted'
    assert result.counting[0].model_total is None


@pytest.mark.parametrize('mode', ['deduction', 'probability'])
def test_contradiction_leaves_later_component_unsearched(mode):
    board = Board([[-1, -1, 2, -1, -1, -1, 1, -1],
                   [-1, 1, 1, -1, -1, -1, -1, -1],
                   [-1, -1, -1, -1, -1, -1, -1, -1]])
    result = analyze_board(board, mode=mode)
    assert len(result.partition) == 2
    failed, = result.components or result.counting
    assert failed.status == 'contradictory'
    assert failed.variables == result.partition[0].variables
    if mode == 'probability':
        assert failed.model_total == 0


@pytest.mark.parametrize('budget, total', [(None, 2), (0, None)])
def test_counting_preserves_indices_across_skipped_groups(monkeypatch, budget, total):
    # Exercise the skip guard with a synthetic partition containing resolved groups.
    board = Board([[-1, 0, -1, -1, 1, -1, -1, 0, -1, -1, 1, -1]])
    groups = tuple(Component(tuple(sorted(c.cells)), (c,)) for c in build_constraints(board))
    safe = groups[0].variables + groups[2].variables
    unresolved = groups[1].variables + groups[3].variables
    partition = ComponentResult(groups, (), DeductionResult(safe, (), unresolved, ()))
    monkeypatch.setattr(analysis, 'build_components', lambda *args, **kwargs: partition)

    result = analyze_board(board, budget, 'probability')
    assert [s.partition_index for s in result.counting] == [1, 3]
    for count in result.counting:
        group = result.partition[count.partition_index]
        assert count.variables == group.variables
        assert count.constraints is group.constraints
        assert count.model_total == total


def test_global_contradiction_preserves_complete_local_counts():
    board = Board([[-1, 1, -1, -1, 1, -1]], total_mines=1)
    result = analyze_board(board, mode='probability')
    assert result.status == 'contradictory'
    assert result.contradictions == ('no globally compatible mine arrangement',)
    assert [s.status for s in result.counting] == ['complete', 'complete']
    assert [s.model_total for s in result.counting] == [2, 2]


def test_names_are_local_and_row_major():
    coordinates = [(r, c) for r in range(2) for c in range(14)]
    names = variable_names(reversed(coordinates))
    assert list(names) == coordinates
    assert [names[c] for c in coordinates] == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ') + ['AA', 'AB']
    assert variable_names([(1, 13)]) == {(1, 13): 'A'}
