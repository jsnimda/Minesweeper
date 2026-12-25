"""Deterministic planning for one solver step; no desktop interaction."""
from dataclasses import dataclass

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisStatus, Consistency


def visible_state(board, cell):
    row, column = cell
    if not (0 <= row < board.rows and 0 <= column < board.columns):
        return None
    if not board.extraction_valid[row, column]:
        return None
    class_id = int(board.visible_predictions[row, column])
    return VISIBLE_CLASSES[class_id] if 0 <= class_id < len(VISIBLE_CLASSES) else None


def select_guess(analysis, board):
    """Return the lowest known risk and its cell, with row-major tie-breaking."""
    if (analysis.safe or analysis.status != AnalysisStatus.COMPLETE
            or analysis.consistency != Consistency.CONSISTENT):
        return None
    unresolved = set(analysis.unresolved)
    mines = set(analysis.mines)
    candidates = ((probability, cell) for cell, probability in (analysis.probabilities or ())
                  if probability is not None and 0 <= probability < 1
                  and cell in unresolved and cell not in mines
                  and visible_state(board, cell) in ('hidden', 'flag'))
    return min(candidates, default=None)


@dataclass(frozen=True)
class GameplayPlan:
    unflag: tuple
    flag: tuple
    reveal: tuple
    guess_probability: object = None


def plan_step(analysis, board, *, auto_flag=True):
    if (analysis.status not in (AnalysisStatus.COMPLETE, AnalysisStatus.BUDGET_EXHAUSTED)
            or analysis.consistency == Consistency.CONTRADICTORY):
        return GameplayPlan((), (), ())
    auto_flag = auto_flag and analysis.status == AnalysisStatus.COMPLETE
    mines = set(analysis.mines)
    for cell in (mines if auto_flag else set()) | set(analysis.safe):
        if visible_state(board, cell) not in ('hidden', 'flag'):
            raise ValueError(f'Unsupported or invalid gameplay target at {cell}')
    flags = {(r, c) for r in range(board.rows) for c in range(board.columns)
             if visible_state(board, (r, c)) == 'flag'}
    guess = select_guess(analysis, board)
    reveal = tuple(sorted(set(analysis.safe))) if analysis.safe else ((guess[1],) if guess is not None else ())
    unflag = flags - mines if auto_flag else flags & set(reveal)
    flag = mines - flags if auto_flag else set()
    return GameplayPlan(tuple(sorted(unflag)), tuple(sorted(flag)), reveal,
                        guess[0] if guess is not None else None)
