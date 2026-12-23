"""Live execution retention driven by published result identities."""
from collections import defaultdict
from dataclasses import dataclass, field, replace

from ..recognition.trace import ExecutionTrace
from .performance_tree import PerformanceNode, acquisition_details, execution_measurements, trace_node


_LABELS = {
    'all recognition': 'Run All',
    'yolo recognition': 'Detection',
    'geometry recognition': 'Geometry',
    'cell recognition': 'Cell recognition',
    'numeric recognition': 'Numeric recognition',
    'solver analysis': 'Solver analysis',
}


@dataclass(frozen=True)
class OperationReference:
    execution_id: str | int
    span_id: int | None


@dataclass
class _Execution:
    identity: str | int
    label: str
    readable_id: str | None
    trace: ExecutionTrace | None = None
    status: str = 'running'
    error: str | None = None
    measurements: dict = field(default_factory=dict)
    acquisition: bool = False


class LivePerformance:
    def __init__(self):
        self._executions = {}
        self._results = {}
        self._latest = None
        self._generation = None

    def _use_generation(self, generation):
        if generation != self._generation:
            self._generation = generation
            self._executions.clear()
            self._results.clear()
            self._latest = None

    def started(self, job, label, generation, execution_id=None, *, readable_id=None):
        self._use_generation(generation)
        if label in _LABELS:
            self._latest = job
            identity = job if execution_id is None else execution_id
            self._executions[job] = _Execution(identity, _LABELS[label], readable_id)

    def acquired(self, generation, image, execution_id, trace, *, readable_id=None):
        if execution_id is None:
            execution_id = id(image)
        self._use_generation(generation)
        self._executions[execution_id] = _Execution(
            execution_id, trace.root.name, readable_id, trace, 'completed', acquisition=True)
        self._results[id(image)] = (image, execution_id, OperationReference(execution_id, trace.root.id))

    def published(self, job, kind, value, selection):
        execution = self._executions.get(job)
        if execution is None:
            return
        result = value.result if kind == 'all' else value
        execution.trace = getattr(result, 'execution_trace', None)
        root_span = execution.trace.root.id if execution.trace is not None else None
        spans = value.operation_spans if kind == 'all' else {}
        measurements = defaultdict(tuple)
        for key, measurement in execution_measurements(kind, value):
            measurements[spans.get(key, root_span)] += (measurement,)
        execution.measurements = dict(measurements)
        partial = kind == 'all' and (value.geometry_error or value.cell_status == 'failed' or value.numeric_errors)
        execution.status = 'partial' if partial else 'completed'

        def associate(owner, key):
            if owner is not None:
                span_id = spans.get(key) if kind == 'all' else root_span
                reference = OperationReference(execution.identity, span_id)
                self._results[id(owner)] = (owner, job, reference)

        if kind in ('all', 'yolo'):
            associate(selection.detection_identity, ('yolo', None))
        if kind == 'geometry' or (kind == 'all' and value.geometry_error is None
                                  and result.geometry_provenance is not None):
            associate(selection.geometry_identity, ('geometry', None))
        if kind == 'all':
            for result_kind, values in (('cell', value.cell_results), ('numeric', value.numeric_results)):
                for index, output in values.items():
                    associate(output, (result_kind, index))
        elif kind not in ('yolo', 'geometry'):
            associate(value, None)

    def failed(self, job, error, *, cancelled=False):
        if (execution := self._executions.get(job)) is not None:
            execution.status = 'cancelled' if cancelled else 'failed'
            execution.error = error

    def settled(self, job, trace):
        if (execution := self._executions.get(job)) is not None:
            if execution.trace is None:
                execution.trace = trace
            if execution.status == 'running':
                execution.status = 'cancelled'

    def operation_for(self, owner):
        """Return the producer of a current source image, stage token or derived result."""
        entry = self._results.get(id(owner))
        return entry[2] if entry is not None and entry[0] is owner else None

    def view(self, generation, selection, cells, numerics, dense, solvers, *, image=None):
        self._use_generation(generation)
        owners = (image, selection.detection_identity, selection.geometry_identity, *cells, *numerics, dense, *solvers)
        current = {id(owner) for owner in owners if owner is not None}
        self._results = {key: entry for key, entry in self._results.items() if key in current}
        live = {job for _, job, _ in self._results.values()}
        roots, traces = [], []
        for job, execution in tuple(self._executions.items()):
            if job not in live and job != self._latest:
                del self._executions[job]
                continue
            if job not in live and execution.status not in ('failed', 'cancelled'):
                continue
            trace = execution.trace
            session_execution_id = execution.readable_id
            label = f'{execution.label} · {session_execution_id or 'Unrecorded'}'
            if trace is not None:
                traces.append(trace)
                root = trace_node(trace, execution.measurements)
                if execution.acquisition:
                    root = replace(root, measurement='Total elapsed time (host wall clock)',
                                   details=root.details + acquisition_details(trace))
            else:
                root = PerformanceNode('', label, 'Execution attempt.',
                                       measurements=execution.measurements.get(None, ()))
            details = root.details + ((('Error', execution.error),) if execution.error is not None else ())
            roots.append(replace(root, key=f'execution:{execution.identity}', label=label,
                                 status=execution.status, details=details, execution_id=execution.identity,
                                 session_execution_id=session_execution_id))
        return tuple(roots), tuple(traces)
