"""Read-only prerequisites and plan preview for a single gameplay step."""
from minesweeper.solver.analysis import AnalysisStatus, Consistency

from .gameplay import plan_step
from .inspection.cell_inspection import recognition_is_carried


def gameplay_readiness(session, solver, pipeline, *, busy=False, auto_flag=True):
    return bound_gameplay_readiness(session, solver.current_result, pipeline, busy=busy, auto_flag=auto_flag)


def bound_gameplay_readiness(session, result, pipeline, *, busy=False, auto_flag=True):
    errors = []
    if busy:
        errors.append('the current operation or capture to finish')
    frame = session.frame
    if frame is None or frame.capture is None or frame.mapping is None:
        errors.append('a mapped capture with retained provenance')
    selection = session.selection
    grid = selection.grid()
    if grid is None or grid.accepted_geometry is None:
        errors.append('selected accepted geometry')
    if pipeline.cell is None:
        errors.append('a loaded cell model')
    plan = None
    if result is None:
        errors.append('current solver analysis')
    else:
        recognition = result.request.recognition
        workload = getattr(recognition.board, 'incremental_workload', None)
        if (recognition_is_carried(recognition, carried_geometry=session.result.carried_geometry)
                or (workload is not None and getattr(workload, 'targeted', False))):
            errors.append('fresh cell predictions')
        analysis = result.analysis
        if analysis.status != AnalysisStatus.COMPLETE or analysis.consistency == Consistency.CONTRADICTORY:
            errors.append('complete, noncontradictory analysis')
        else:
            try:
                plan = plan_step(analysis, recognition.board, auto_flag=auto_flag)
            except ValueError as exc:
                errors.append(str(exc))
            if plan is not None and not (plan.unflag or plan.flag or plan.reveal):
                errors.append('executable actions')
    return errors, plan


def plan_description(plan):
    if plan is None:
        return 'No gameplay plan available'
    message = f'Plan: {len(plan.unflag)} unflag, {len(plan.flag)} flag, {len(plan.reveal)} reveal'
    if plan.guess_probability is not None:
        message += f'; guess lowest known risk {float(plan.guess_probability) * 100:.2f}%'
    return message
