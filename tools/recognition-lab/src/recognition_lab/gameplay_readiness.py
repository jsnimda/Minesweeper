"""Read-only prerequisites and plan preview for a single gameplay step."""
from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE
from minesweeper.solver.analysis import AnalysisStatus, Consistency

from .gameplay import plan_step
from .solver_probability import format_probability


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
        if (getattr(selection, 'showing_restored_result', False)
                and selection.is_restored_cell(selection.geometry_id(), recognition)
                and not _restored_models_match(session, recognition, pipeline)):
            errors.append('current detection, geometry and cell models')
        analysis = result.analysis
        if (analysis.status not in (AnalysisStatus.COMPLETE, AnalysisStatus.BUDGET_EXHAUSTED)
                or analysis.consistency == Consistency.CONTRADICTORY):
            errors.append('noncontradictory analysis with a supported outcome')
        else:
            try:
                plan = plan_step(analysis, result.request.recognition.board, auto_flag=auto_flag)
            except ValueError as exc:
                errors.append(str(exc))
            if plan is not None and not (plan.unflag or plan.flag or plan.reveal):
                if analysis.status == AnalysisStatus.BUDGET_EXHAUSTED:
                    errors.append('a proven safe reveal after budget exhaustion')
                else:
                    errors.append('executable actions')
    return errors, plan


def _restored_models_match(session, recognition, pipeline):
    if pipeline.cell is None or not pipeline.geometry_is_current(session.result):
        return False
    fingerprint = getattr(pipeline.cell_identity, 'sha256', None)
    film = getattr(getattr(pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
    return bool(fingerprint and fingerprint == recognition.checkpoint_sha256
                and (not film or recognition.film_surface_context_enabled == pipeline.film_surface_context_enabled))


def plan_description(plan):
    if plan is None:
        return 'No gameplay plan available'
    message = f'Plan: {len(plan.unflag)} unflag, {len(plan.flag)} flag, {len(plan.reveal)} reveal'
    if plan.guess_probability is not None:
        message += f'; guess lowest known risk {format_probability(plan.guess_probability)}'
    return message
