"""Best-effort recording of independently requested solver analyses."""
from dataclasses import asdict
from fractions import Fraction

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome


def _snapshot(value):
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator}
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    return value


def record_solver_input(repo, context_id, work_id, board, detection_index):
    artifact = repo.store.create_artifact(context_id, 'solver_input')
    payload = {'cells': board.cells, 'total_mines': board.total_mines}
    if detection_index is not None:
        payload['detection_index'] = detection_index
    repo.register_payload(artifact.id, payload)
    repo.store.add_input(work_id, artifact.id)
    return artifact


def solver_result_payload(result):
    return {'analysis': _snapshot(asdict(result.analysis)), 'duration_ms': result.duration_ms}


class SolverExecutionRecorder:
    def __init__(self, recorder, log_event, *, capture_sources=None):
        self.recorder = recorder
        self.log_event = log_event
        self.capture_sources = capture_sources
        self._job = None

    def _error(self, exc):
        self.log_event('error', 'history', f'Solver recording failed: {type(exc).__name__}: {exc}', None)

    def started(self, request, board_holder, frame=None):
        self._job = None
        execution = None
        try:
            context = self.recorder.context_for_workflow(frame)
            if context is None:
                return
            settings = request.settings
            configuration = ConfigurationSnapshot({'mode': str(settings.mode.value if hasattr(settings.mode, 'value') else settings.mode),
                                                   'total_mines': settings.total_mines,
                                                   'node_budget': settings.node_budget})
            store = self.recorder.repository.store
            execution = store.create_execution(context.id, 'solver analysis', configuration=configuration)
            self._job = (execution.id, context.id, board_holder, None)
            store.transition(execution.id, Lifecycle.RUNNING)
        except Exception as exc:
            self._error(exc)
            if execution is not None:
                self._finish(Lifecycle.CANCELLED, Outcome('recording_failed'))
            return
        try:
            recognition = request.recognition
            detection_index = recognition.grid.detection_index
            self._job = (execution.id, context.id, board_holder, detection_index)
            if self.capture_sources is not None:
                for identity in self.capture_sources(recognition, context.id):
                    store.add_input(execution.id, identity)
        except Exception as exc:
            self._error(exc)

    @property
    def execution_id(self):
        return self._job[0] if self._job is not None else None

    def record_attempt_trace(self, trace):
        if self._job is None or trace is None:
            return
        execution_id, context_id, _, _ = self._job
        try:
            self.recorder.repository.record_result_payload(context_id, 'solver_trace', trace,
                                                           producer_id=execution_id)
        except Exception as exc:
            self._error(exc)

    def _finish(self, status, outcome=None, result=None):
        job, self._job = self._job, None
        if job is None:
            return
        execution_id, context_id, holder, detection_index = job
        repo = self.recorder.repository
        try:
            board = record_solver_input(repo, context_id, execution_id, holder[0], detection_index) if holder else None
        except Exception as exc:
            self._error(exc)
            board = None
        try:
            if result is not None:
                artifact = repo.record_result_payload(context_id, 'solver_result',
                    solver_result_payload(result), producer_id=execution_id)
                self.recorder.associate_solver(result, board, artifact)
        except Exception as exc:
            self._error(exc)
        if result is not None and result.execution_trace is not None:
            try:
                repo.record_result_payload(context_id, 'solver_trace', result.execution_trace, producer_id=execution_id)
            except Exception as exc:
                self._error(exc)
        try:
            repo.store.transition(execution_id, status, outcome=outcome)
        except Exception as exc:
            self._error(exc)

    def succeeded(self, result):
        self._finish(Lifecycle.COMPLETED, result=result)

    def failed(self, error):
        self._finish(Lifecycle.FAILED, Outcome('worker_failure', error))

    def cancelled(self, error):
        self._finish(Lifecycle.CANCELLED, Outcome('worker_cancelled', error))

    def finished(self):
        self._finish(Lifecycle.CANCELLED, Outcome('result_not_delivered'))
