"""Best-effort recording of independently requested solver analyses."""
from dataclasses import asdict
from fractions import Fraction

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome
from .resolution import IMAGE_TYPES, gameplay_cell_binding


def _snapshot(value):
    if isinstance(value, Fraction):
        return {'numerator': value.numerator, 'denominator': value.denominator}
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_snapshot(item) for item in value)
    return value


def record_solver_input(repo, context_id, work_id, board, detection_index):
    payload = {'cells': board.cells, 'total_mines': board.total_mines}
    if detection_index is not None:
        payload['detection_index'] = detection_index
    artifact = repo.record_result_payload(context_id, 'solver_input', payload)
    if work_id is not None:
        repo.store.add_input(work_id, artifact.id)
    return artifact


def solver_result_payload(result):
    return {'analysis': _snapshot(asdict(result.analysis)), 'duration_ms': result.duration_ms}


class SolverExecutionRecorder:
    def __init__(self, recorder, log_event, *, capture_sources=None, retain_cell_input=None, display_numeric=None):
        self.recorder = recorder
        self.log_event = log_event
        self.capture_sources = capture_sources
        self.retain_cell_input = retain_cell_input
        self.display_numeric = display_numeric
        self._displayed_numeric = ()
        self._fallback_input = None
        self._job = None

    def _error(self, exc):
        self.log_event('error', 'history', f'Solver recording failed: {type(exc).__name__}: {exc}', None)

    def started(self, request, board_holder, frame=None):
        self._job = self._fallback_input = None
        self._displayed_numeric = ()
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
            if self.display_numeric is not None:
                self._displayed_numeric = self.display_numeric(frame, context.id)
        except Exception as exc:
            self._error(exc)
        try:
            recognition = request.recognition
            detection_index = recognition.grid.detection_index
            self._job = (execution.id, context.id, board_holder, detection_index)
            if self.capture_sources is not None:
                for identity in self.capture_sources(recognition, context.id):
                    store.add_input(execution.id, identity)
            if frame is not None and not any(artifact.artifact_type in IMAGE_TYPES
                                             for artifact in store.input_artifacts(execution.id)):
                image = self.recorder.image_for_frame(frame)
                if image is not None:
                    self._fallback_input = (image.id, recognition, frame)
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

    def _finish(self, status, outcome=None, result=None, *, obsolete=False):
        job, self._job = self._job, None
        fallback, self._fallback_input = self._fallback_input, None
        displayed, self._displayed_numeric = self._displayed_numeric, ()
        if job is None:
            return
        execution_id, context_id, holder, detection_index = job
        repo = self.recorder.repository
        try:
            board = record_solver_input(repo, context_id, execution_id, holder[0], detection_index) if holder else None
        except Exception as exc:
            self._error(exc)
            board = None
        artifact = None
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
            inputs = repo.store.input_artifacts(execution_id)
            images = [item.id for item in inputs if item.artifact_type in IMAGE_TYPES]
            source = images[0] if len(images) == 1 else None
            evidence = tuple(item.id for item in inputs if item.artifact_type in (
                'recognition_detection', 'recognition_geometry', 'recognition_cells', 'solver_input')
                and repo.has_payload(item.id))
            evidence += tuple(gameplay_cell_binding(repo, inputs))
            evidence += displayed
            if fallback is not None and not obsolete and (artifact is not None or board is not None):
                source, recognition, frame = fallback
                if self.retain_cell_input is not None:
                    cell = self.retain_cell_input(recognition, frame, context_id)
                    if cell is not None:
                        evidence += (cell.id,)
            if artifact is not None and not obsolete:
                evidence += (artifact.id,)
                complete = source is not None and any(repo.store.get(key).artifact_type == 'recognition_cells' for key in evidence)
                repo.link_result(execution_id, disposition='accepted' if complete else 'partial',
                                 source_id=source, artifacts=evidence)
            elif board is not None and not obsolete and status == Lifecycle.FAILED:
                repo.link_result(execution_id, disposition='partial', source_id=source, artifacts=evidence)
            else:
                repo.link_result(execution_id, disposition='obsolete' if obsolete else 'unavailable')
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

    def discarded(self, trace=None, error=None, cancelled=False):
        self.record_attempt_trace(trace)
        if error is None:
            self._finish(Lifecycle.COMPLETED, obsolete=True)
        else:
            status = Lifecycle.CANCELLED if cancelled else Lifecycle.FAILED
            self._finish(status, Outcome('worker_cancelled' if cancelled else 'worker_failure', error),
                         obsolete=True)

    def finished(self):
        self._finish(Lifecycle.CANCELLED, Outcome('result_not_delivered'))
