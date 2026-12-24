"""Single-worker operation lifecycle and GUI-thread delivery."""
import traceback
from concurrent.futures import CancelledError
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, QThread, Signal, Slot

from ..recognition.trace import observe_trace


class Worker(QThread):
    succeeded = Signal(object, int, int)
    failed = Signal(str, str, int, int)
    progress = Signal(str, str)

    def __init__(self, fn, generation, job, *, with_progress=False):
        super().__init__()
        self.fn = fn
        self.generation = generation
        self.job = job
        self.with_progress = with_progress

        self._traces = []
        self.cancelled = False

    @property
    def trace(self):
        """A worker attempt can supply its trace when it recorded one root."""
        return self._traces[0] if len(self._traces) == 1 else None

    def run(self):
        try:
            with observe_trace(self._traces.append):
                result = self.fn(self.progress.emit) if self.with_progress else self.fn()
            self.succeeded.emit(result, self.generation, self.job)
        except Exception as exc:
            self.cancelled = isinstance(exc, CancelledError)
            self.failed.emit(f'{type(exc).__name__}: {exc}', traceback.format_exc()[-12000:],
                             self.generation, self.job)


@dataclass(frozen=True)
class Operation:
    job: int
    label: str
    guard_generation: bool
    done: Callable[[object], None]
    history_configuration: Callable[[], dict] | None = None
    history_reused_inputs: object | None = None


class OperationController(QObject):
    started = Signal(object)
    progress = Signal(str, str, int)
    succeeded = Signal(object, object)
    failed = Signal(object, str, str)
    finished = Signal()
    settled = Signal(object, object)
    discarded = Signal(object, object, object, bool)

    def __init__(self, current_generation, log_event, parent=None):
        super().__init__(parent)
        self._current_generation = current_generation
        self._log_event = log_event
        self.worker: Worker | None = None
        self.operation: Operation | None = None
        self.current_job = 0

    @property
    def active(self):
        return self.worker is not None

    def start_worker(self, fn, done, guard_generation=True, operation='recognition'):
        self._start(fn, done, guard_generation, operation, with_progress=False)

    def start_recognition_worker(self, fn, done, *, operation, configuration, reused_inputs=None, with_progress=False):
        """Schedule normally, carrying a GUI-thread History configuration supplier."""
        self._start(fn, done, True, operation, with_progress=with_progress, history_configuration=configuration,
                    history_reused_inputs=reused_inputs)

    def start_with_progress(self, fn, done, *, guard_generation, operation):
        self._start(fn, done, guard_generation, operation, with_progress=True)

    def _start(self, fn, done, guard_generation, label, *, with_progress, history_configuration=None,
               history_reused_inputs=None):
        if self.active:
            return
        self.current_job += 1
        self.operation = Operation(self.current_job, label, guard_generation, done, history_configuration,
                                   history_reused_inputs)
        worker = Worker(fn, self._current_generation(), self.current_job, with_progress=with_progress)
        self.worker = worker
        worker.succeeded.connect(self._worker_succeeded)
        worker.failed.connect(self._worker_failed)
        worker.progress.connect(self._worker_progress)
        worker.finished.connect(self._worker_finished)
        self.started.emit(self.operation)
        worker.start()

    def _accepted_operation(self, generation, job, severity, obsolete_message):
        operation = self.operation
        if operation is None or operation.job != job:
            self._log_event(severity, 'operation', obsolete_message, job)
        elif operation.guard_generation and generation != self._current_generation():
            self._log_event(severity, operation.label, obsolete_message, job)
        else:
            return operation
        return None

    @Slot(str, str)
    def _worker_progress(self, key, message):
        if self.worker is not None and self.sender() is self.worker:
            self.progress.emit(key, message, self.worker.job)

    @Slot(object, int, int)
    def _worker_succeeded(self, result, generation, job):
        operation = self._accepted_operation(generation, job, 'info', 'Obsolete completion ignored')
        if operation is not None:
            operation.done(result)
            self.succeeded.emit(operation, result)
        elif self.operation is not None and self.operation.job == job:
            self.discarded.emit(self.operation, self.worker.trace, None, False)

    @Slot(str, str, int, int)
    def _worker_failed(self, error, details, generation, job):
        operation = self._accepted_operation(generation, job, 'warning', f'Obsolete failure ignored: {details}')
        if operation is not None:
            self.failed.emit(operation, error, details)
        elif self.operation is not None and self.operation.job == job:
            self.discarded.emit(self.operation, self.worker.trace, error, self.worker.cancelled)

    @Slot()
    def _worker_finished(self):
        if self.worker is None or self.sender() is not self.worker:
            return
        worker, operation = self.worker, self.operation
        self.worker = None
        self.operation = None
        self.settled.emit(operation, worker.trace)
        self.finished.emit()
