"""Worker completion reports, independent of whether publication was still eligible."""
from .results import CompleteRecognition, RecognitionResult


def run_failures(outcome: CompleteRecognition, *, include_cells: bool) -> list[str]:
    failures = []
    if outcome.geometry_error:
        failures.append('geometry failed')
    if include_cells and outcome.cell_status == 'failed':
        failures.append('cell recognition failed')
    if outcome.numeric_errors:
        failures.append(f'{len(outcome.numeric_errors)} numeric recognition failure(s)')
    return failures


def completion_summary(result) -> tuple[str, str]:
    if isinstance(result, CompleteRecognition):
        failures = run_failures(result, include_cells=True)
        if failures:
            return 'warning', 'Completed with ' + '; '.join(failures)
    return 'info', 'Completed'


def grid_validation_messages(result):
    upstream = result.result if isinstance(result, CompleteRecognition) else result
    if isinstance(upstream, RecognitionResult):
        for index, grid in enumerate(upstream.grids, 1):
            validation = grid.compact_result
            if validation is not None:
                yield (f'Grid {index}: global {getattr(validation, "status", "unavailable")}; '
                       f'accepted={getattr(validation, "accepted", "unavailable")}; '
                       f'reasons={getattr(validation, "reasons", "unavailable")}')
