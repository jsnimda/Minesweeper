"""Read-only solver details for the selected recognition cell."""
from dataclasses import dataclass
from fractions import Fraction

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisStatus, Consistency

from .cell_inspection import recognition_is_carried


@dataclass(frozen=True)
class SolverCellDetails:
    state: str
    probability: Fraction | None
    method: str | None
    completion: str | None
    consistency: str | None
    warnings: tuple[str, ...]


def solver_cell_details(recognition, selected, solver_result, *, carried_geometry=False):
    """Resolve cell details from a current result; never start solver work."""
    unavailable = SolverCellDetails('unavailable', None, None, None, None, ())
    if recognition is None or selected is None:
        return unavailable
    board = recognition.board
    row, column = selected
    if not (0 <= row < board.rows and 0 <= column < board.columns) or not board.extraction_valid[row, column]:
        return unavailable
    raw = int(board.visible_predictions[row, column])
    if not 0 <= raw < len(VISIBLE_CLASSES):
        return unavailable
    name = VISIBLE_CLASSES[raw]
    revealed = name in ('revealed_empty', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight')
    state = 'revealed' if revealed else 'unavailable'
    warnings = []
    if recognition_is_carried(recognition, carried_geometry=carried_geometry):
        warnings.append('Recognition data carried forward from a previous frame.')
    if solver_result is None or solver_result.request.recognition is not recognition:
        return SolverCellDetails(state, None, None, None, None, tuple(warnings))
    analysis = solver_result.analysis
    if analysis.consistency == Consistency.UNKNOWN:
        warnings.append('Board consistency is unknown.')
    probability = None
    if analysis.status != AnalysisStatus.CONTRADICTORY and analysis.consistency != Consistency.CONTRADICTORY:
        if not revealed:
            if selected in analysis.safe:
                state = 'proven safe'
            elif selected in analysis.mines:
                state = 'proven mine'
            elif selected in analysis.unresolved:
                state = 'unresolved'
            probability = dict(analysis.probabilities or ()).get(selected)
    return SolverCellDetails(state, probability, analysis.method.value.replace('_', ' '),
                             analysis.status.value.replace('_', ' '), analysis.consistency.value,
                             tuple(warnings))


def format_solver_cell_details(details: SolverCellDetails) -> str:
    """Format solver values separately from recognition confidence."""
    probability = details.probability
    exact = ('unknown' if probability is None else
             f'{probability.numerator}/{probability.denominator} (exact)')
    method = details.method or 'unavailable'
    completion = details.completion or 'unavailable'
    consistency = {'consistent': 'proven consistent', 'unknown': 'unknown',
                   'contradictory': 'contradiction proven'}.get(details.consistency, 'unavailable')
    text = (f'State: {details.state}\nMine probability: {exact}\n'
            f'Method: {method}\nCompletion: {completion}\nConsistency: {consistency}')
    return '\n'.join((text, *details.warnings))
