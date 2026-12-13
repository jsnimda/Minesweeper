"""Selected-grid visualization of proven safe solver cells."""
import skia

from minesweeper.solver.analysis import AnalysisStatus, Consistency

from ..inspection.cell_inspection import selected_bounds


SAFE_COLOR = 0x6622c55e  # Translucent green; independent of recognition overlay opacity.


def visible_solver_result(controller, enabled, mode):
    """Read the live selected result; never display contradictory analysis."""
    if not enabled or mode not in ('Source image', 'Recognized board'):
        return None
    result = controller.current_result
    if (result is None or result.analysis.status == AnalysisStatus.CONTRADICTORY
            or result.analysis.consistency == Consistency.CONTRADICTORY):
        return None
    return result


def solver_overlay_description(result, *, carried_geometry=False):
    """Describe uncertainty and any predictions carried from an earlier frame."""
    if result is None:
        return 'Solver safe-cell overlay unavailable or off.'
    analysis = result.analysis
    message = 'Green: solver-proven safe cells, conditional on recognition.'
    if analysis.consistency == Consistency.UNKNOWN:
        message += ' Board consistency is unknown.'
    recognition = result.request.recognition
    workload = getattr(recognition.board, 'incremental_workload', None)
    if (getattr(recognition, 'carried_forward', False) or
            (carried_geometry and workload is not None and
             getattr(workload, 'targeted', False) and getattr(workload, 'unrequested_slots', 0))):
        message += ' Recognition data carried forward from a previous frame.'
    if analysis.status == AnalysisStatus.BUDGET_EXHAUSTED:
        message += ' Analysis is incomplete; retained proofs are shown.'
    return message


def draw_solver_safe_cells(canvas, controller, enabled, mode):
    """Draw only live selected-grid safe cells in the requested viewer space."""
    result = visible_solver_result(controller, enabled, mode)
    if result is None:
        return
    board = result.request.recognition.board
    paint = skia.Paint(Color=SAFE_COLOR, AntiAlias=True)
    for cell in result.analysis.safe:
        bounds = selected_bounds(board, cell, mode)
        if bounds is not None:
            canvas.drawRect(skia.Rect.MakeLTRB(*bounds), paint)
