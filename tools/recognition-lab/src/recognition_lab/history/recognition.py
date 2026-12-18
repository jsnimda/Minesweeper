"""GUI-thread lifecycle recording for independently scheduled recognition jobs."""
from dataclasses import dataclass

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome


RECOGNITION_LABELS = frozenset({
    'all recognition', 'yolo recognition', 'geometry recognition',
    'cell recognition', 'numeric recognition', 'dense inspection',
})


@dataclass
class _Job:
    operation: object
    execution_id: str
    terminal: Lifecycle | None = None
    outcome: Outcome | None = None


class RecognitionExecutionRecorder:
    """Observe existing job signals without scheduling or recording worker spans.

    The caller invokes these methods on the GUI thread. A finished job with no
    accepted success/failure signal is recorded as cancelled (for example, an
    obsolete generation). Lifecycle timing measures GUI-side scheduling and
    delivery, not inference stage timings.
    """
    def __init__(self, recorder, log_event):
        self.recorder = recorder
        self.log_event = log_event
        self._jobs = {}

    def _log_failure(self, operation, exc):
        self.log_event('error', 'history', f'Recognition recording failed: {type(exc).__name__}: {exc}', operation.job)

    def started(self, operation, frame):
        if operation.label not in RECOGNITION_LABELS or frame is None:
            return
        execution = None
        store = self.recorder.repository.store
        try:
            context = self.recorder.current_context
            if context is None:
                return
            artifact = self.recorder.image_for_frame(frame)
            if artifact is None:
                return
            supplier = getattr(operation, 'history_configuration', None)
            if supplier is None:
                raise ValueError('Recognition request has no configuration supplier')
            configuration = ConfigurationSnapshot(supplier())
            execution = store.create_execution(context.id, operation.label, configuration=configuration)
            self._jobs[operation.job] = _Job(operation, execution.id)
            store.add_input(execution.id, artifact.id)
            store.transition(execution.id, Lifecycle.RUNNING)
        except Exception as exc:
            self._log_failure(operation, exc)
            if execution is not None:
                self._finish(operation, Lifecycle.CANCELLED, Outcome('recording_failed'))

    def _finish(self, operation, status, outcome=None):
        item = self._jobs.get(operation.job)
        if item is None:
            return
        # Once observed, the intended outcome survives failed writes and cannot
        # be reclassified by a later finished signal or another job.
        if item.terminal is None:
            item.terminal, item.outcome = status, outcome
        try:
            self.recorder.repository.store.transition(item.execution_id, item.terminal, outcome=item.outcome)
        except Exception as exc:
            self._log_failure(item.operation, exc)
        else:
            self._jobs.pop(operation.job, None)

    def succeeded(self, operation):
        self._finish(operation, Lifecycle.COMPLETED)

    def failed(self, operation, error):
        self._finish(operation, Lifecycle.FAILED, Outcome('worker_failure', error))

    def finished(self):
        for item in tuple(self._jobs.values()):
            self._finish(item.operation, Lifecycle.CANCELLED, Outcome('result_not_delivered'))
