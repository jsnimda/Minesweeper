"""Actual host wall-clock spans, independent of Qt and inference libraries.

A trace belongs to one invocation, not a screenshot or a collection of retained
stage timings. Context is local to each execution thread. Future concurrent
workers must explicitly receive the recorder and parent span ID, and finish
before the owning job snapshots the trace. No accelerator synchronization is
introduced here: overlapping host intervals do not establish GPU overlap.
"""
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from itertools import count
from threading import Lock, current_thread, get_ident
from time import perf_counter_ns
from uuid import uuid4


@dataclass(frozen=True)
class TraceSpan:
    id: int
    parent_id: int | None
    name: str
    start_ns: int
    end_ns: int
    thread_id: int
    thread_name: str
    status: str
    error_type: str | None = None
    inputs: int | None = None
    passes: int | None = None
    device: str | None = None
    logical_inputs: int | None = None
    padded_inputs: int | None = None
    batch_policy: str | None = None
    bucket_size: int | None = None

    @property
    def duration_ms(self):
        return (self.end_ns - self.start_ns) / 1e6


@dataclass(frozen=True)
class ExecutionTrace:
    id: str
    spans: tuple[TraceSpan, ...]

    @property
    def root(self):
        return self.spans[0]

    def offset_ms(self, span):
        return (span.start_ns - self.root.start_ns) / 1e6


class TraceRecorder:
    def __init__(self):
        self._id = uuid4().hex
        self._ids = count()
        self._lock = Lock()
        self._spans = []
        self._active = set()
        self._parent = ContextVar('trace_parent', default=None)

    @contextmanager
    def span(self, name, *, inputs=None, passes=None, device=None, parent_id=None,
             logical_inputs=None, padded_inputs=None, batch_policy=None, bucket_size=None):
        parent = self._parent.get() if parent_id is None else parent_id
        with self._lock:
            identity = next(self._ids)
            self._active.add(identity)
        token = self._parent.set(identity)
        thread_id, thread_name = get_ident(), current_thread().name
        device = None if device is None else str(device)
        error = None
        start = perf_counter_ns()
        try:
            yield identity
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            end = perf_counter_ns()
            self._parent.reset(token)
            event = TraceSpan(identity, parent, name, start, end, thread_id, thread_name,
                              'failed' if error is not None else 'completed', error,
                              inputs, passes, device, logical_inputs, padded_inputs, batch_policy, bucket_size)
            with self._lock:
                self._spans.append(event)
                self._active.remove(identity)

    def snapshot(self):
        with self._lock:
            if self._active:
                raise RuntimeError('Cannot snapshot an active trace')
            spans = tuple(sorted(self._spans, key=lambda span: span.id))
        if not spans or spans[0].parent_id is not None or any(s.parent_id is None for s in spans[1:]):
            raise ValueError('A trace must contain one root span')
        by_id = {span.id: span for span in spans}
        for span in spans[1:]:
            parent = by_id.get(span.parent_id)
            if (parent is None or parent.id >= span.id or not
                    parent.start_ns <= span.start_ns <= span.end_ns <= parent.end_ns):
                raise ValueError('Trace span must be contained in its recorded parent')
        return ExecutionTrace(self._id, spans)


_current = ContextVar('recognition_trace', default=None)


def trace_scope(name, **metadata):
    recorder = _current.get()
    return nullcontext() if recorder is None else recorder.span(name, **metadata)


def traced_job(name, attach):
    """Record a top-level successful job; nested calls use the active recorder.

    Attach only after the root closes, so published results contain immutable
    complete traces. Exceptions propagate unchanged. A failed top-level job
    has no retained result in the current recognition lifecycle.
    """
    def decorate(function):
        @wraps(function)
        def wrapped(*args, **kwargs):
            if _current.get() is not None:
                with trace_scope(name):
                    return function(*args, **kwargs)
            recorder = TraceRecorder()
            token = _current.set(recorder)
            try:
                with recorder.span(name):
                    result = function(*args, **kwargs)
                return attach(result, recorder.snapshot())
            finally:
                _current.reset(token)
        return wrapped
    return decorate


def retained_traces(result, cells=(), numerics=(), dense=None, solvers=()):
    """Separate retained jobs, never concatenate unrelated time origins.

    Run All owns its nested spans, not each of its returned values. Standalone
    jobs own their own traces. A detection-only trace can survive geometry reruns.
    The caller supplies currently eligible derived results.
    """
    if result is None:
        return ()
    traces = {}
    for trace in (getattr(result, 'detection_trace', None), getattr(result, 'execution_trace', None),
                  *(getattr(value, 'execution_trace', None) for value in (*cells, *numerics, dense, *solvers))):
        if trace is not None:
            traces[trace.id] = trace
    return tuple(sorted(traces.values(), key=lambda trace: trace.root.start_ns))
