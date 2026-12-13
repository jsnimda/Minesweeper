from dataclasses import dataclass
from typing import Iterable

Coordinate = tuple[int, int]


@dataclass(frozen=True, init=False)
class Board:
    """Immutable rectangular board: clues 0–8, unresolved -1, mine -2."""

    cells: tuple[tuple[int, ...], ...]
    total_mines: int | None

    def __init__(self, cells: Iterable[Iterable[int]], total_mines: int | None = None):
        rows = tuple(tuple(row) for row in cells)
        if not rows or not rows[0] or any(len(row) != len(rows[0]) for row in rows):
            raise ValueError("board must be a nonempty rectangle")
        if any(type(cell) is not int or not -2 <= cell <= 8 for row in rows for cell in row):
            raise ValueError("cells must be integers from -2 through 8")
        if total_mines is not None and (
            type(total_mines) is not int or not 0 <= total_mines <= len(rows) * len(rows[0])
        ):
            raise ValueError("total_mines must be an integer between zero and board area")
        object.__setattr__(self, "cells", rows)
        object.__setattr__(self, "total_mines", total_mines)

    @property
    def rows(self) -> int:
        return len(self.cells)

    @property
    def columns(self) -> int:
        return len(self.cells[0])
