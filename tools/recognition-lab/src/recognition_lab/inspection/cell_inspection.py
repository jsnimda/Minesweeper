"""Recognition-cell coordinates and read-only inspector data."""
from dataclasses import dataclass
import math

import numpy as np


CELL_SIZE = 32


def hit_cell(board, mode, x, y):
    """Return zero-based row and column for half-open cells in the displayed space."""
    if board is None or not math.isfinite(x) or not math.isfinite(y):
        return None
    if mode == 'Source image':
        if not (board.x_edges[0] <= x < board.x_edges[-1] and board.y_edges[0] <= y < board.y_edges[-1]):
            return None
        return (int(np.searchsorted(board.y_edges, y, side='right') - 1),
                int(np.searchsorted(board.x_edges, x, side='right') - 1))
    if mode == 'Recognized board' and 0 <= x < board.columns * CELL_SIZE and 0 <= y < board.rows * CELL_SIZE:
        return int(y // CELL_SIZE), int(x // CELL_SIZE)
    return None


def cell_targets(selection, mode):
    """Cell results eligible for inspection in the displayed coordinate space."""
    if mode == 'Source image':
        return selection.cell_results()
    if mode == 'Recognized board' and selection.cell_result is not None:
        return ((selection.geometry_id(), selection.cell_result),)
    return ()


def hit_recognition(selection, mode, x, y):
    """Resolve the topmost source grid, or just the displayed reconstructed board."""
    candidates = reversed(cell_targets(selection, mode))
    for identity, result in candidates:
        cell = hit_cell(result.board, mode, x, y)
        if cell is not None:
            return identity, cell
    return None


def selected_bounds(board, selected, mode):
    if board is None or selected is None:
        return None
    row, col = selected
    if not 0 <= row < board.rows or not 0 <= col < board.columns:
        return None
    if mode == 'Source image':
        return (float(board.x_edges[col]), float(board.y_edges[row]),
                float(board.x_edges[col+1]), float(board.y_edges[row+1]))
    if mode == 'Recognized board':
        return (col * CELL_SIZE, row * CELL_SIZE, (col+1) * CELL_SIZE, (row+1) * CELL_SIZE)
    return None


def probability_rows(names, values):
    """Highest first, canonical index breaks ties; retain every class."""
    return tuple((names[index], float(values[index])) for index in
                 sorted(range(len(names)), key=lambda index: (-float(values[index]), index)))


@dataclass(frozen=True)
class CellDetails:
    row: int
    column: int
    rectangle: tuple[float, float, float, float]
    patch: np.ndarray
    valid: bool
    prediction: str | None = None
    confidence: float | None = None
    visible: tuple | None = None
    surface: tuple | None = None
    content: tuple | None = None
    invalid_mass: float | None = None


def cell_details(board, selected):
    if board is None or selected is None:
        return None
    row, col = selected
    if not 0 <= row < board.rows or not 0 <= col < board.columns:
        return None
    rect = tuple(float(value) for value in board.source_rectangles[row, col])
    patch = board.cell_images[row, col]
    valid = bool(board.extraction_valid[row, col])
    if not valid:
        return CellDetails(row, col, rect, patch, False)
    from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

    visible = board.visible_probabilities[row, col]
    surface = None if board.surface_probabilities is None else probability_rows(SURFACE_CLASSES, board.surface_probabilities[row, col])
    content = None if board.content_probabilities is None else probability_rows(CONTENT_CLASSES, board.content_probabilities[row, col])
    invalid = None if board.invalid_mass is None else float(board.invalid_mass[row, col])
    return CellDetails(row, col, rect, patch, True, VISIBLE_CLASSES[int(board.visible_predictions[row, col])],
                       float(np.max(visible)), probability_rows(VISIBLE_CLASSES, visible), surface, content, invalid)


def recognition_is_carried(recognition, *, carried_geometry=False):
    """Whether some or all displayed cell predictions came from an earlier frame."""
    if recognition is None:
        return False
    workload = getattr(recognition.board, 'incremental_workload', None)
    return bool(getattr(recognition, 'carried_forward', False) or
                (carried_geometry and workload is not None and
                 getattr(workload, 'targeted', False) and getattr(workload, 'unrequested_slots', 0)))
