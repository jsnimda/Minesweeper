import pytest

from minesweeper.solver.board import Board
from minesweeper.solver.components import build_components
from minesweeper.solver.constraints import Constraint


def assert_partition(result):
    variables = [v for component in result.components for v in component.variables]
    variables.extend(result.unconstrained)
    assert len(variables) == len(set(variables))
    assert set(variables) == set(result.propagation.unresolved)
    for component in result.components:
        assert set(component.variables) == set().union(*(c.cells for c in component.constraints))


def test_independent_components_and_isolated_cells():
    result = build_components(Board([[-1, 1, -1, -1, -1, 1, -1, -1, -1]]))
    assert [c.variables for c in result.components] == [((0, 0), (0, 2)), ((0, 4), (0, 6))]
    assert result.unconstrained == ((0, 3), (0, 7), (0, 8))
    assert_partition(result)


def test_transitive_connections():
    result = build_components(Board([[-1, 1, -1, 1, -1, 1, -1]]))
    assert len(result.components) == 1
    assert result.components[0].variables == ((0, 0), (0, 2), (0, 4), (0, 6))
    assert len(result.components[0].constraints) == 3
    assert_partition(result)


def test_no_constraints_and_resolved_clues():
    for board, expected in [(Board([[-1, -1]]), ((0, 0), (0, 1))),
                            (Board([[0, -1]]), ())]:
        result = build_components(board)
        assert result.components == ()
        assert result.unconstrained == expected
        assert_partition(result)


def test_global_count_does_not_connect_components():
    cells = [[-1, 1, -1, -1, -1, 1, -1]]
    plain = build_components(Board(cells))
    with_total = build_components(Board(cells, total_mines=2))
    assert with_total.components == plain.components
    assert with_total.unconstrained == plain.unconstrained
    assert_partition(with_total)


def test_global_propagation_changes_partition():
    result = build_components(Board([[1, -1, -1]], total_mines=1))
    assert result.propagation.mines == ((0, 1),)
    assert result.propagation.safe == ((0, 2),)
    assert result.components == result.unconstrained == ()
    assert_partition(result)


@pytest.mark.parametrize('board', [Board([[0, -1, 1]]), Board([[-2, -1]], 0)])
def test_contradiction_returns_no_partition(board):
    result = build_components(board)
    assert result.propagation.contradictions
    assert result.components == result.unconstrained == ()


def test_propagation_splits_connected_constraints():
    board = Board([[1, 2, 4, -2, -1],
                   [-1, -1, -1, -1, -1],
                   [-1, 3, -1, -1, 2],
                   [-1, -1, -1, -1, 1]])
    result = build_components(board)
    assert result.propagation.mines == ((1, 1), (1, 2), (1, 3))
    assert result.propagation.safe == ((1, 0),)
    assert [c.variables for c in result.components] == [
        ((1, 4), (2, 3), (3, 3)),
        ((2, 0), (2, 2), (3, 0), (3, 1), (3, 2)),
    ]
    assert result.components[1].constraints == (Constraint(
        (2, 1), frozenset({(2, 0), (2, 2), (3, 0), (3, 1), (3, 2)}), 1),)
    assert result.unconstrained == ((0, 4),)
    assert_partition(result)
