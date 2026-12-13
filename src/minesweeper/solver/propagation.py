"""Basic deduction conditional on correct input, not a satisfiability test.

Local consistency does not prove global satisfiability.
"""

from dataclasses import dataclass

from .board import Board, Coordinate
from .constraints import build_constraints


@dataclass(frozen=True)
class DeductionResult:
    """Sorted newly deduced cells, remaining unresolved cells, and contradictions."""

    safe: tuple[Coordinate, ...]
    mines: tuple[Coordinate, ...]
    unresolved: tuple[Coordinate, ...]
    contradictions: tuple[str, ...]


def deduce(board: Board) -> DeductionResult:
    """Propagate zero/full local and global constraints until stable.

    On contradiction, no actionable deductions are returned and unresolved
    contains every originally unresolved cell. This is not a satisfiability test.
    """
    return _deduce_with_known(board, set(), set())


def _deduce_with_known(board: Board, known_safe: set[Coordinate],
                       known_mines: set[Coordinate]) -> DeductionResult:
    """Propagate with previously proven values for originally unresolved cells."""
    constraints = build_constraints(board)
    unknown = {(r, c) for r, row in enumerate(board.cells)
               for c, value in enumerate(row) if value == -1}
    confirmed = sum(value == -2 for row in board.cells for value in row)
    safe = set(known_safe)
    mines = set(known_mines)
    while True:
        next_safe: set[Coordinate] = set()
        next_mines: set[Coordinate] = set()
        errors: list[str] = []

        def apply(cells: set[Coordinate], remaining: int, label: str) -> None:
            if remaining < 0 or remaining > len(cells):
                errors.append(f"{label}: requires {remaining} mines in {len(cells)} cells")
            elif remaining == 0:
                next_safe.update(cells)
            elif remaining == len(cells):
                next_mines.update(cells)

        for constraint in constraints:
            cells = set(constraint.cells) - safe - mines
            apply(cells, constraint.mines - len(constraint.cells & mines),
                  f"clue {constraint.clue}")
        if board.total_mines is not None:
            apply(unknown - safe - mines, board.total_mines - confirmed - len(mines),
                  "global mine count")
        for cell in sorted(next_safe & next_mines):
            errors.append(f"conflicting deductions at {cell}")
        if errors:
            return DeductionResult((), (), tuple(sorted(unknown)), tuple(errors))
        if not next_safe and not next_mines:
            return DeductionResult(tuple(sorted(safe)), tuple(sorted(mines)),
                                   tuple(sorted(unknown - safe - mines)), ())
        safe.update(next_safe)
        mines.update(next_mines)
