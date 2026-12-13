"""Convert one board's canonical visible predictions to solver input.

Recognition predictions are observations, not verified game state. Solver
results are conditional on these predictions and any supplied mine count.
"""

from operator import index
from typing import TYPE_CHECKING

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.board import Board

if TYPE_CHECKING:
    from cell_recognition.inference import BoardRecognitionResult


_VALUES = {
    'revealed_empty': 0,
    'one': 1, 'two': 2, 'three': 3, 'four': 4,
    'five': 5, 'six': 6, 'seven': 7, 'eight': 8,
    'hidden': -1, 'flag': -1, 'question_mark': -1,
}


def board_from_recognition(prediction: 'BoardRecognitionResult',
                           total_mines: int | None = None) -> Board:
    """Convert a rectangular board result, retaining zero-based row/column positions.

    Invalid extraction slots, invalid class IDs, and terminal-game classes are
    rejected. Unverified flags are unresolved, never confirmed mines.
    """
    valid = prediction.extraction_valid
    classes = prediction.visible_predictions
    if (len(valid.shape) != 2 or not all(valid.shape) or classes.shape != valid.shape):
        raise ValueError('extraction_valid and visible_predictions must have matching nonempty 2D shapes')
    if valid.dtype.kind != 'b':
        raise ValueError('extraction_valid must be a boolean array')
    rows = []
    for row in range(valid.shape[0]):
        values = []
        for column in range(valid.shape[1]):
            position = (row, column)
            if not valid[position]:
                raise ValueError(f'invalid extraction slot at {position}')
            raw = classes[position]
            try:
                if isinstance(raw, bool) or (getattr(raw, 'dtype', None) is not None and raw.dtype.kind == 'b'):
                    raise TypeError
                class_id = index(raw)
            except TypeError as exc:
                raise ValueError(f'invalid class ID at {position}: {raw!r}') from exc
            if class_id < 0 or class_id >= len(VISIBLE_CLASSES):
                raise ValueError(f'invalid class ID at {position}: {class_id}')
            name = VISIBLE_CLASSES[class_id]
            if name not in _VALUES:
                raise ValueError(f'unsupported terminal-game class {name!r} at {position}')
            values.append(_VALUES[name])
        rows.append(values)
    return Board(rows, total_mines=total_mines)
