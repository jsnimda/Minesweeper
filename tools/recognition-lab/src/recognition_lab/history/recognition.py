"""GUI-thread lifecycle recording for independently scheduled recognition jobs."""
from dataclasses import dataclass, field

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome
from .result_snapshots import (cell_result_snapshot, dense_inspection_snapshot,
                               grid_result_snapshot, numeric_result_snapshot)
from .stage_traces import stage_evidence
from .trace_timing import occurrence_from_trace_span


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
    pending_operations: dict = field(default_factory=dict)
    trace_processed: bool = False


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
        store = self.recorder.repository.store
        for identity, (target, target_outcome) in tuple(item.pending_operations.items()):
            try:
                current = store.get(identity)
                if current.status == Lifecycle.PENDING and target in (Lifecycle.COMPLETED, Lifecycle.FAILED):
                    store.transition(identity, Lifecycle.RUNNING)
                store.transition(identity, target, outcome=target_outcome)
            except Exception as exc:
                self._log_failure(item.operation, exc)
            else:
                del item.pending_operations[identity]
        if item.pending_operations:
            return
        try:
            store.transition(item.execution_id, item.terminal, outcome=item.outcome)
        except Exception as exc:
            self._log_failure(item.operation, exc)
        else:
            self._jobs.pop(operation.job, None)

    def _record_trace(self, item, kind, result, execution):
        """Import known stage spans once; lifecycle timestamps reflect registration."""
        if item.trace_processed:
            return
        item.trace_processed = True
        repository, store = self.recorder.repository, self.recorder.repository.store
        owner = result.result if kind == 'all' else result
        trace = getattr(owner, 'execution_trace', None)
        if trace is not None:
            try:
                repository.record_result_payload(execution.input_context_id, 'recognition_trace', trace,
                                                 producer_id=execution.id)
            except Exception as exc:
                self._log_failure(item.operation, exc)
        try:
            stages = list(stage_evidence(kind, result, trace))
        except Exception as exc:
            self._log_failure(item.operation, exc)
            return
        for name, category, span, target, target_outcome in stages:
            try:
                record = store.create_operation(execution.id, name, category=category,
                                                thread_id=None if span is None else span.thread_id)
            except Exception as exc:
                self._log_failure(item.operation, exc)
                continue
            # Actual recognition outcome is independent of any History write.
            item.pending_operations[record.id] = (target, target_outcome)
            if span is not None:
                try:
                    store.record_operation_occurrence(record.id, occurrence_from_trace_span(trace, span, category=category))
                except Exception as exc:
                    self._log_failure(item.operation, exc)
            try:
                if target in (Lifecycle.COMPLETED, Lifecycle.FAILED):
                    store.transition(record.id, Lifecycle.RUNNING)
                store.transition(record.id, target, outcome=target_outcome)
            except Exception as exc:
                self._log_failure(item.operation, exc)
            else:
                del item.pending_operations[record.id]

    def record_result(self, job, kind, result):
        """Register only values accepted by the recognition controller on the GUI thread."""
        item = self._jobs.get(job)
        if item is None or item.terminal is not None:
            return
        operation = item.operation
        repository = self.recorder.repository
        try:
            execution = repository.store.get(item.execution_id)
        except Exception as exc:
            self._log_failure(operation, exc)
            return

        self._record_trace(item, kind, result, execution)

        def record(artifact_type, build):
            try:
                payload = build()
                repository.record_result_payload(execution.input_context_id, artifact_type, payload,
                                                 producer_id=execution.id)
            except Exception as exc:
                self._log_failure(operation, exc)

        if kind == 'all':
            record('recognition_grid', lambda: grid_result_snapshot(result.result))
            if result.cell is not None:
                record('recognition_cells', lambda: cell_result_snapshot(result.cell))
            for value in result.numeric_results.values():
                record('recognition_numeric', lambda value=value: numeric_result_snapshot(value))
        elif kind in ('yolo', 'geometry'):
            record('recognition_grid', lambda: grid_result_snapshot(result, detections_reused=kind == 'geometry'))
        elif kind == 'cell':
            record('recognition_cells', lambda: cell_result_snapshot(
                result, incremental=execution.configuration.values['cell']['incremental']))
        elif kind == 'numeric':
            record('recognition_numeric', lambda: numeric_result_snapshot(result))
        elif kind == 'dense':
            record('dense_inspection', lambda: dense_inspection_snapshot(result))

    def succeeded(self, operation):
        self._finish(operation, Lifecycle.COMPLETED)

    def failed(self, operation, error):
        self._finish(operation, Lifecycle.FAILED, Outcome('worker_failure', error))

    def finished(self):
        for item in tuple(self._jobs.values()):
            self._finish(item.operation, Lifecycle.CANCELLED, Outcome('result_not_delivered'))
