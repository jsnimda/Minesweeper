from collections.abc import Iterable

from minesweeper.solver.board import Coordinate


def variable_names(variables: Iterable[Coordinate]) -> dict[Coordinate, str]:
    """Assign spreadsheet names in row-major order within one component."""
    names = {}
    for number, coordinate in enumerate(sorted(variables), 1):
        name = ''
        while number:
            number, digit = divmod(number - 1, 26)
            name = chr(ord('A') + digit) + name
        names[coordinate] = name
    return names
