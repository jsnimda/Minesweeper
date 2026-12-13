from dataclasses import dataclass

from .board import Board, Coordinate


@dataclass(frozen=True)
class Constraint:
    """A clue's unresolved neighbors and their required mine count."""

    clue: Coordinate
    cells: frozenset[Coordinate]
    mines: int


def build_constraints(board: Board) -> tuple[Constraint, ...]:
    """Construct local constraints in row-major clue order, including impossible ones."""
    constraints = []
    for r, row in enumerate(board.cells):
        for c, value in enumerate(row):
            if value < 0:
                continue
            neighbors = [(nr, nc) for nr in range(max(0, r - 1), min(board.rows, r + 2))
                         for nc in range(max(0, c - 1), min(board.columns, c + 2))
                         if (nr, nc) != (r, c)]
            unknown = frozenset(p for p in neighbors if board.cells[p[0]][p[1]] == -1)
            confirmed = sum(board.cells[nr][nc] == -2 for nr, nc in neighbors)
            constraints.append(Constraint((r, c), unknown, value - confirmed))
    return tuple(constraints)
