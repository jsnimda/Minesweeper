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
from math import prod
from threading import Lock, current_thread, get_ident
from time import perf_counter_ns
from uuid import uuid4


_LAYOUT_DIMENSIONS = {
    'NCHW': (4, {'batch': 0, 'channels': 1, 'height': 2, 'width': 3}),
    'NHWC': (4, {'batch': 0, 'height': 1, 'width': 2, 'channels': 3}),
    'NC': (2, {'batch': 0}),
    'NTC': (3, {'batch': 0}),
    'N': (1, {'batch': 0}),
}


@dataclass(frozen=True, slots=True)
class TensorMetadata:
    """Immutable metadata describing one runtime tensor, never its storage.

    Shape is the only dimensional record; element count and named dimensions
    are derived from it and the layout when that layout establishes meaning.
    """
    name: str
    shape: tuple[int, ...]
    dtype: str
    device: str
    logical_size_bytes: int
    layout: str | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError('Tensor name must be a nonempty string')
        if type(self.shape) is not tuple or any(type(value) is not int or value < 0 for value in self.shape):
            raise ValueError('Tensor shape must be an immutable tuple of nonnegative integers')
        if not isinstance(self.dtype, str) or not self.dtype:
            raise ValueError('Tensor data type must be a nonempty string')
        if not isinstance(self.device, str) or not self.device:
            raise ValueError('Tensor device must be a nonempty string')
        if type(self.logical_size_bytes) is not int or self.logical_size_bytes < 0:
            raise ValueError('Tensor logical size must be a nonnegative integer')
        if self.layout is not None and (not isinstance(self.layout, str) or not self.layout):
            raise ValueError('Tensor layout must be a nonempty string or None')

    @property
    def elements(self):
        return prod(self.shape)

    def dimension(self, name):
        spec = _LAYOUT_DIMENSIONS.get(self.layout)
        if spec is None or len(self.shape) != spec[0]:
            return None
        index = spec[1].get(name)
        return None if index is None else self.shape[index]

    @property
    def batch_size(self):
        return self.dimension('batch')

    @property
    def channels(self):
        return self.dimension('channels')

    @property
    def height(self):
        return self.dimension('height')

    @property
    def width(self):
        return self.dimension('width')


def describe_tensor(tensor, name, layout=None):
    """Read inexpensive metadata from an actual runtime tensor."""
    dtype = str(tensor.dtype)
    if dtype.startswith('torch.'):
        dtype = dtype[len('torch.'):]
    return TensorMetadata(
        name=name,
        shape=tuple(int(value) for value in tensor.shape),
        dtype=dtype,
        device=str(tensor.device),
        logical_size_bytes=int(tensor.numel()) * int(tensor.element_size()),
        layout=layout,
    )


def _resolve_tensors(value):
    if callable(value):
        try:
            value = value()
        except Exception:
            return None
    if value is None:
        return None
    if isinstance(value, TensorMetadata):
        value = (value,)
    resolved = []
    for item in value:
        if item is None:
            continue
        if not isinstance(item, TensorMetadata):
            raise TypeError('Tensor metadata must use TensorMetadata values')
        resolved.append(item)
    return tuple(resolved) if resolved else None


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
    input_tensors: tuple[TensorMetadata, ...] | None = None
    output_tensors: tuple[TensorMetadata, ...] | None = None
    forward_subsystem: str | None = None
    forward_operation: str | None = None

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
    def span(self, name, *, inputs=None, passes=None, device=None, parent_id=None, detached=False,
             input_tensors=None, output_tensors=None, forward_subsystem=None, forward_operation=None):
        """Detached spans use explicit parents and can close in a later callback."""
        parent = self._parent.get() if parent_id is None and not detached else parent_id
        with self._lock:
            identity = next(self._ids)
            self._active.add(identity)
        token = None if detached else self._parent.set(identity)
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
            if token is not None:
                self._parent.reset(token)
            # Resolve lazy tensor descriptions after the measured host interval.
            resolved_inputs = _resolve_tensors(input_tensors)
            resolved_outputs = _resolve_tensors(output_tensors)
            event = TraceSpan(identity, parent, name, start, end, thread_id, thread_name,
                              'failed' if error is not None else 'completed', error,
                              inputs, passes, device, resolved_inputs, resolved_outputs,
                              forward_subsystem, forward_operation)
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
_observer = ContextVar('recognition_trace_observer', default=None)


@contextmanager
def observe_trace(callback):
    token = _observer.set(callback)
    try:
        yield
    finally:
        _observer.reset(token)


def trace_scope(name, **metadata):
    recorder = _current.get()
    return nullcontext() if recorder is None else recorder.span(name, **metadata)


def _describe_active_tensor(tensor, name, layout=None):
    """Avoid touching tensor metadata when no trace recorder is active."""
    if _current.get() is None:
        return None
    return describe_tensor(tensor, name, layout)


def _describe_active_tensors(entries):
    """Describe named tensors only while a trace recorder is active."""
    if _current.get() is None:
        return None
    metadata = []
    for name, tensor, layout in entries:
        if tensor is None:
            continue
        value = describe_tensor(tensor, name, layout)
        if value is not None:
            metadata.append(value)
    return tuple(metadata) if metadata else None


def _trace_active():
    return _current.get() is not None


# Inference packages can optionally use these host-supplied descriptor helpers
# without importing Recognition Lab or constructing descriptors themselves.
trace_scope.describe_tensor = _describe_active_tensor
trace_scope.describe_tensors = _describe_active_tensors
trace_scope.is_active = _trace_active


@contextmanager
def trace_context(recorder, parent_id=None):
    """Attach an explicit recorder and parent scope for detached work and nested spans."""
    if recorder is None:
        yield
        return
    current = _current.set(recorder)
    try:
        parent = recorder._parent.set(parent_id)
        try:
            yield
        finally:
            recorder._parent.reset(parent)
    finally:
        _current.reset(current)


def traced_job(name, attach):
    """Record a top-level successful job; nested calls use the active recorder.

    Attach only after the root closes. The worker can observe the completed
    trace even when the call raises or its result is discarded.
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
                try:
                    with recorder.span(name):
                        result = function(*args, **kwargs)
                finally:
                    trace = recorder.snapshot()
                    observer = _observer.get()
                    if observer is not None:
                        observer(trace)
                return attach(result, trace)
            finally:
                _current.reset(token)
        return wrapped
    return decorate
