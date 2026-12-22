"""Recognition-cell coordinates and read-only inspector data."""
from dataclasses import dataclass
import math

import numpy as np


def hit_cell(board, x, y):
    """Return the zero-based row and column in half-open source coordinates."""
    if board is None or not math.isfinite(x) or not math.isfinite(y):
        return None
    if not (board.x_edges[0] <= x < board.x_edges[-1] and board.y_edges[0] <= y < board.y_edges[-1]):
        return None
    return (int(np.searchsorted(board.y_edges, y, side='right') - 1),
            int(np.searchsorted(board.x_edges, x, side='right') - 1))


def hit_recognition(selection, x, y):
    """Resolve the topmost source grid."""
    for identity, result in reversed(selection.cell_results()):
        cell = hit_cell(result.board, x, y)
        if cell is not None:
            return identity, cell
    return None


def selected_bounds(board, selected):
    if board is None or selected is None:
        return None
    row, col = selected
    if not 0 <= row < board.rows or not 0 <= col < board.columns:
        return None
    return (float(board.x_edges[col]), float(board.y_edges[row]),
            float(board.x_edges[col+1]), float(board.y_edges[row+1]))


def probability_rows(names, values):
    """Highest first, canonical index breaks ties; retain every class."""
    return tuple((names[index], float(values[index])) for index in
                 sorted(range(len(names)), key=lambda index: (-float(values[index]), index)))


@dataclass(frozen=True)
class CellDetails:
    row: int
    column: int
    rectangle: tuple[float, float, float, float]
    patch: np.ndarray | None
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
    return prediction_details(
        row, col, rect, patch, board.visible_predictions[row, col],
        board.visible_probabilities[row, col],
        None if board.surface_probabilities is None else board.surface_probabilities[row, col],
        None if board.content_probabilities is None else board.content_probabilities[row, col],
        None if board.invalid_mass is None else float(board.invalid_mass[row, col]),
    )


def prediction_details(row, col, rect, patch, prediction, visible, surface, content, invalid_mass=None):
    from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES

    return CellDetails(
        row, col, rect, patch, True, VISIBLE_CLASSES[int(prediction)],
        float(np.max(visible)), probability_rows(VISIBLE_CLASSES, visible),
        None if surface is None else probability_rows(SURFACE_CLASSES, surface),
        None if content is None else probability_rows(CONTENT_CLASSES, content),
        invalid_mass,
    )


def recorded_cell_details(snapshot, board, selected, source):
    row, col = selected
    rect = selected_bounds(board, selected)
    if rect is None:
        return None
    patch = None
    if source is not None:
        left, top, right, bottom = rect
        x0, y0 = max(0, math.floor(left)), max(0, math.floor(top))
        x1, y1 = min(source.width, math.ceil(right)), min(source.height, math.ceil(bottom))
        if x0 < x1 and y0 < y1:
            patch = np.asarray(source.crop((x0, y0, x1, y1)).convert("RGB"))
    if not snapshot.extraction_valid[row][col]:
        return CellDetails(row, col, rect, patch, False)
    return prediction_details(
        row, col, rect, patch, snapshot.predictions[row][col], snapshot.visible_probabilities[row][col],
        None if snapshot.surface_probabilities is None else snapshot.surface_probabilities[row][col],
        None if snapshot.content_probabilities is None else snapshot.content_probabilities[row][col],
    )


def recognition_is_carried(recognition, *, carried_geometry=False):
    """Whether some or all displayed cell predictions came from an earlier frame."""
    if recognition is None:
        return False
    workload = getattr(recognition.board, 'incremental_workload', None)
    return bool(getattr(recognition, 'carried_forward', False) or
                (carried_geometry and workload is not None and
                 getattr(workload, 'targeted', False) and getattr(workload, 'unrequested_slots', 0)))
