"""UI-independent, in-memory execution records and organizational hierarchy.

Records returned by the store are immutable snapshots. After a transition, get()
(or children()) returns the new snapshot; previously returned objects stay valid.
IDs and organizational child order remain stable. No causality is implied.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from time import monotonic_ns
from types import MappingProxyType
from typing import TypeVar
from uuid import uuid4

from .timing import OccurrenceTiming, RecordedOccurrence


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Lifecycle(str, Enum):
    PENDING = 'pending'
    RUNNING = 'running'
    COMPLETED = 'completed'
    FAILED = 'failed'
    CANCELLED = 'cancelled'
    SKIPPED = 'skipped'


_TERMINAL = frozenset({Lifecycle.COMPLETED, Lifecycle.FAILED, Lifecycle.CANCELLED, Lifecycle.SKIPPED})
_TRANSITIONS = {
    Lifecycle.PENDING: frozenset({Lifecycle.RUNNING, Lifecycle.CANCELLED, Lifecycle.SKIPPED}),
    Lifecycle.RUNNING: frozenset({Lifecycle.COMPLETED, Lifecycle.FAILED, Lifecycle.CANCELLED}),
}


def _freeze(value, active=None):
    """Copy supported values recursively; reject cycles and arbitrary objects."""
    if value is None or type(value) in (bool, int, float, str, bytes):
        return value
    if type(value) not in (dict, list, tuple):
        raise TypeError(f'Unsupported configuration value: {type(value).__name__}')
    active = set() if active is None else active
    if id(value) in active:
        raise ValueError('Cyclic configuration')
    active.add(id(value))
    try:
        if type(value) is dict:
            if any(type(key) is not str for key in value):
                raise TypeError('Configuration keys must be strings')
            return MappingProxyType({key: _freeze(item, active) for key, item in value.items()})
        return tuple(_freeze(item, active) for item in value)
    finally:
        active.remove(id(value))


@dataclass(frozen=True, slots=True, init=False)
class ConfigurationSnapshot:
    """Copied mapping of string keys and scalar, dict, list or tuple values."""
    values: Mapping[str, object]

    def __init__(self, values: dict):
        if type(values) is not dict:
            raise TypeError('Configuration must be a dict')
        object.__setattr__(self, 'values', _freeze(values))


@dataclass(frozen=True, slots=True)
class Outcome:
    """Domain-specific code and optional human-readable detail, independent of status."""
    code: str
    detail: str | None = None


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    created_at: datetime
    readable_id: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True)
class InputContext:
    id: str
    session_id: str
    created_at: datetime
    source_type: str
    source_description: str
    readable_id: str | None = field(default=None, kw_only=True)


@dataclass(frozen=True, slots=True, kw_only=True)
class Work:
    created_at: datetime
    created_ns: int
    status: Lifecycle = Lifecycle.PENDING
    started_at: datetime | None = None
    started_ns: int | None = None
    finished_at: datetime | None = None
    finished_ns: int | None = None
    outcome: Outcome | None = None
    readable_id: str | None = field(default=None, kw_only=True)

    @property
    def duration_ns(self) -> int | None:
        """Elapsed monotonic time for started, finished work; otherwise None."""
        if self.started_ns is None or self.finished_ns is None:
            return None
        return self.finished_ns - self.started_ns


@dataclass(frozen=True, slots=True)
class WorkflowResultLink:
    """References to retained evidence at a workflow boundary."""
    role: str
    disposition: str
    source_id: str | None
    artifact_ids: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Execution(Work):
    id: str
    input_context_id: str
    name: str
    configuration: ConfigurationSnapshot | None = None
    recognition_results: tuple[WorkflowResultLink, ...] = ()


@dataclass(frozen=True, slots=True)
class Iteration(Work):
    id: str
    execution_id: str
    name: str


@dataclass(frozen=True, slots=True)
class Operation(Work):
    id: str
    execution_id: str
    iteration_id: str | None
    name: str
    parent_operation_id: str | None = None
    category: str | None = None
    thread_id: str | int | None = None
    occurrence: RecordedOccurrence | None = None


@dataclass(frozen=True, slots=True)
class Event:
    id: str
    event_type: str
    work_id: str
    timestamp: datetime
    timestamp_ns: int
    detail: str | None = None
    artifact_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ArtifactReference:
    id: str
    artifact_type: str
    input_context_id: str
    label: str | None = None
    producer_id: str | None = None


Entity = Session | InputContext | Execution | Iteration | Operation | Event | ArtifactReference
T = TypeVar('T', bound=Entity)

_READABLE_PREFIXES = {
    Session: 'SES',
    InputContext: 'CTX',
    Execution: 'E',
    Iteration: 'I',
    Operation: 'OP',
}


class ExecutionStore:
    """Create records, traverse children, and transition work explicitly.

    Independent acquisitions get separate contexts. IDs are unique across the
    store. Work can start only while its organizational and span parents run;
    terminal parents cannot have pending or running descendants. No outcomes propagate.
    """
    def __init__(self, *, id_factory: Callable[[], str] | None = None,
                 clock: Callable[[], datetime] = _now,
                 monotonic_clock: Callable[[], int] = monotonic_ns):
        self._id_factory = id_factory or (lambda: uuid4().hex)
        self._clock = clock
        self._monotonic_clock = monotonic_clock
        self._last_tick: int | None = None
        self._entities: dict[str, Entity] = {}
        self._used_ids: set[str] = set()
        # Session numbers are store-wide. Descendant numbers are scoped to
        # their session UUID. These counters survive history clearing.
        self._readable_counters: dict[tuple[str | None, str], int] = {}
        self._history_payloads: dict | None = None
        self._children: dict[str, list[str]] = {}
        self._events: dict[str, list[str]] = {}
        self._initial_artifacts: dict[str, list[str]] = {}
        self._inputs: dict[str, list[str]] = {}
        self._outputs: dict[str, list[str]] = {}
        self._consumers: dict[str, list[str]] = {}
        self._predecessors: dict[str, list[str]] = {}
        self._successors: dict[str, list[str]] = {}

    def get(self, entity_id: str) -> Entity:
        return self._entities[entity_id]

    def link_workflow_result(self, execution_id: str, link: WorkflowResultLink) -> None:
        execution = self._parent(execution_id, Execution)
        if any(existing.role == link.role for existing in execution.recognition_results):
            raise ValueError(f'Workflow already has a {link.role} result')
        references = link.artifact_ids if link.source_id is None else (link.source_id, *link.artifact_ids)
        for identity in references:
            artifact = self._parent(identity, ArtifactReference)
            if artifact.input_context_id != execution.input_context_id:
                raise ValueError('Workflow result belongs to another input context')
        self._entities[execution_id] = replace(
            execution, recognition_results=(*execution.recognition_results, link))

    def children(self, entity_id: str) -> tuple[Entity, ...]:
        """Immediate organizational children in creation order, not span children."""
        self.get(entity_id)
        return tuple(self._entities[key] for key in self._children[entity_id])

    def _claim_history_payloads(self, payloads: dict) -> None:
        """Bind one repository's payload ownership to this store's clear."""
        if self._history_payloads is not None:
            raise ValueError('Execution store already belongs to a history repository')
        self._history_payloads = payloads

    def clear_history(self) -> None:
        """Remove historical records, preserving sessions, identity and clock state.

        Single-writer callers must stop all running work before clearing. Pending
        records can be discarded without inventing lifecycle transitions. When
        repository-owned, this also releases its retained payloads.
        """
        if any(isinstance(item, Work) and item.status == Lifecycle.RUNNING
               for item in self._entities.values()):
            raise ValueError('Cannot clear history while work is running')
        self._entities = {key: item for key, item in self._entities.items()
                          if isinstance(item, Session)}
        self._children = {key: [] for key in self._entities}
        self._events.clear()
        self._initial_artifacts.clear()
        self._inputs.clear()
        self._outputs.clear()
        self._consumers.clear()
        self._predecessors.clear()
        self._successors.clear()
        if self._history_payloads is not None:
            self._history_payloads.clear()

    def _parent(self, entity_id: str, kind: type[T]) -> T:
        parent = self.get(entity_id)
        if not isinstance(parent, kind):
            raise ValueError(f'Parent {entity_id!r} must be {kind.__name__}')
        return parent

    def _with_readable_id(self, entity: T) -> T:
        if isinstance(entity, Session):
            session_id = None
        elif isinstance(entity, InputContext):
            session_id = entity.session_id
        elif isinstance(entity, (Execution, Iteration, Operation)):
            context = self._parent(self._context_id(entity), InputContext)
            session_id = context.session_id
        else:
            return entity
        prefix = _READABLE_PREFIXES[type(entity)]
        key = (session_id, prefix)
        number = self._readable_counters.get(key, 0) + 1
        entity = replace(entity, readable_id=f'{prefix}{number:04d}')
        self._readable_counters[key] = number
        return entity

    def _add(self, entity: T, parent_id: str | None = None) -> T:
        if not isinstance(entity.id, str) or not entity.id:
            raise ValueError('Identity must be a nonempty string')
        if entity.id in self._used_ids:
            raise ValueError(f'Duplicate identity: {entity.id!r}')
        entity = self._with_readable_id(entity)
        if isinstance(entity, Work):
            self._last_tick = entity.created_ns
        self._entities[entity.id] = entity
        self._used_ids.add(entity.id)
        self._children[entity.id] = []
        if parent_id is not None:
            self._children[parent_id].append(entity.id)
        return entity

    def _tick(self) -> int:
        """Read and validate a timestamp; commit it only with a successful update."""
        tick = self._monotonic_clock()
        if type(tick) is not int:
            raise ValueError('Monotonic clock must return an integer')
        if self._last_tick is not None and tick < self._last_tick:
            raise ValueError('Monotonic clock moved backwards')
        return tick

    def _creation_time(self) -> dict:
        return {'created_at': self._clock(), 'created_ns': self._tick()}

    @staticmethod
    def _require_open(*parents: Work) -> None:
        if any(parent.status in _TERMINAL for parent in parents):
            raise ValueError('Cannot create work under a terminal parent')

    def create_session(self) -> Session:
        return self._add(Session(self._id_factory(), self._clock()))

    def create_input_context(self, session_id: str, *, source_type: str,
                             source_description: str) -> InputContext:
        self._parent(session_id, Session)
        return self._add(InputContext(self._id_factory(), session_id, self._clock(),
                                      source_type, source_description), session_id)

    def create_input_context_with_initial_artifacts(self, session_id: str, *, source_type: str,
                                                    source_description: str,
                                                    artifact_types: tuple[str, ...]):
        """Atomically create a context and its producer-free initial references."""
        self._parent(session_id, Session)
        ids = [self._id_factory() for _ in range(1 + len(artifact_types))]
        if any(not isinstance(value, str) or not value for value in ids):
            raise ValueError('Identity must be a nonempty string')
        if len(set(ids)) != len(ids) or any(value in self._used_ids for value in ids):
            raise ValueError('Duplicate identity')
        context = InputContext(ids[0], session_id, self._clock(), source_type, source_description)
        artifacts = tuple(ArtifactReference(identity, kind, context.id)
                          for identity, kind in zip(ids[1:], artifact_types))
        context = self._add(context, session_id)
        for artifact in artifacts:
            self._add(artifact)
        self._initial_artifacts[context.id] = [artifact.id for artifact in artifacts]
        return context, artifacts

    def create_execution(self, input_context_id: str, name: str, *,
                         configuration: ConfigurationSnapshot | None = None) -> Execution:
        self._parent(input_context_id, InputContext)
        if configuration is not None and not isinstance(configuration, ConfigurationSnapshot):
            raise TypeError('configuration must be a ConfigurationSnapshot')
        return self._add(Execution(self._id_factory(), input_context_id, name, configuration,
                                   **self._creation_time()), input_context_id)

    def create_iteration(self, execution_id: str, name: str) -> Iteration:
        parent = self._parent(execution_id, Execution)
        self._require_open(parent)
        return self._add(Iteration(self._id_factory(), execution_id, name,
                                   **self._creation_time()), execution_id)

    def create_operation(self, parent_id: str, name: str, *, parent_operation_id: str | None = None,
                         category: str | None = None, thread_id: str | int | None = None) -> Operation:
        parent = self.get(parent_id)
        if isinstance(parent, Execution):
            execution_id, iteration_id = parent.id, None
        elif isinstance(parent, Iteration):
            execution_id, iteration_id = parent.execution_id, parent.id
        else:
            raise ValueError('Operation parent must be an Execution or Iteration')
        self._require_open(parent, self._parent(execution_id, Execution))
        if parent_operation_id is not None:
            span = self._parent(parent_operation_id, Operation)
            if (span.execution_id, span.iteration_id) != (execution_id, iteration_id):
                raise ValueError('Nested operation must have the same execution and iteration')
            self._require_open(span)
        return self._add(Operation(self._id_factory(), execution_id, iteration_id, name,
                                   parent_operation_id, category, thread_id,
                                   **self._creation_time()), parent_id)

    def _parents(self, record: Work) -> tuple[Work, ...]:
        parents = []
        if isinstance(record, (Iteration, Operation)):
            parents.append(self._parent(record.execution_id, Execution))
        if isinstance(record, Operation):
            if record.iteration_id is not None:
                parents.append(self._parent(record.iteration_id, Iteration))
            if record.parent_operation_id is not None:
                parents.append(self._parent(record.parent_operation_id, Operation))
        return tuple(parents)

    def _depends_on(self, record: Work, target_id: str) -> bool:
        return any(parent.id == target_id or self._depends_on(parent, target_id)
                   for parent in self._parents(record))

    def transition(self, entity_id: str, status: Lifecycle, *, outcome: Outcome | None = None) -> Work:
        """Replace a work snapshot, leaving earlier snapshots and children intact."""
        record = self.get(entity_id)
        if not isinstance(record, Work):
            raise ValueError('Only work records have lifecycle states')
        if not isinstance(status, Lifecycle) or status not in _TRANSITIONS.get(record.status, ()):
            raise ValueError('Invalid lifecycle transition')
        if outcome is not None and (not isinstance(outcome, Outcome) or status not in _TERMINAL):
            raise ValueError('Outcome requires a terminal transition')
        if status == Lifecycle.RUNNING and any(p.status != Lifecycle.RUNNING for p in self._parents(record)):
            raise ValueError('All work parents must be running')
        if status in _TERMINAL and any(isinstance(item, Work) and item.status in (Lifecycle.PENDING, Lifecycle.RUNNING)
                                       and self._depends_on(item, entity_id)
                                       for item in self._entities.values()):
            raise ValueError('Cannot finish while descendants are pending or running')
        now, tick = self._clock(), self._tick()
        changes = {'status': status, 'outcome': outcome}
        if status == Lifecycle.RUNNING:
            changes.update(started_at=now, started_ns=tick)
        else:
            changes.update(finished_at=now, finished_ns=tick)
        updated = replace(record, **changes)
        self._last_tick = tick
        self._entities[entity_id] = updated
        return updated


    def record_operation_occurrence(self, operation_id: str, occurrence: OccurrenceTiming) -> Operation:
        """Attach measured occurrence data without changing lifecycle timestamps.

        The source clock can differ from the store's injectable recording clock.
        One operation has at most one associated occurrence; raw traces remain
        independently retainable. Previously returned snapshots are unchanged.
        """
        operation = self._parent(operation_id, Operation)
        if not isinstance(occurrence, OccurrenceTiming):
            raise TypeError('Expected OccurrenceTiming')
        if operation.occurrence is not None:
            raise ValueError('Operation already has occurrence timing')
        recorded_at, recorded_ns = self._clock(), self._tick()
        updated = replace(operation, occurrence=RecordedOccurrence(occurrence, recorded_at, recorded_ns))
        self._last_tick = recorded_ns
        self._entities[operation_id] = updated
        return updated

    def _work(self, work_id: str) -> Execution | Iteration | Operation:
        work = self.get(work_id)
        if not isinstance(work, (Execution, Iteration, Operation)):
            raise ValueError('Expected an execution, iteration or operation')
        return work

    def _context_id(self, work: Execution | Iteration | Operation) -> str:
        if isinstance(work, Execution):
            return work.input_context_id
        return self._parent(work.execution_id, Execution).input_context_id

    def _artifact_work(self, work_id: str) -> Execution | Operation:
        work = self.get(work_id)
        if not isinstance(work, (Execution, Operation)):
            raise ValueError('Artifact input/output requires an execution or operation')
        return work

    def _same_context(self, work: Execution | Iteration | Operation, context_id: str) -> None:
        if self._context_id(work) != context_id:
            raise ValueError('Relationships must stay within an input context')

    def record_event(self, work_id: str, event_type: str, *, detail: str | None = None,
                     artifact_ids: tuple[str, ...] = ()) -> Event:
        """Record an observation against work in any state, including terminal.

        Events never change lifecycle or imply a transition. Post-terminal events
        describe later observations, not backdated occurrences. Artifact references
        must belong to the same input context as the work.
        """
        work = self._work(work_id)
        artifact_ids = tuple(artifact_ids)
        if len(set(artifact_ids)) != len(artifact_ids):
            raise ValueError('Duplicate event artifact')
        for artifact_id in artifact_ids:
            artifact = self._parent(artifact_id, ArtifactReference)
            self._same_context(work, artifact.input_context_id)
        event = Event(self._id_factory(), event_type, work_id, self._clock(), self._tick(),
                      detail, artifact_ids)
        self._add(event)
        self._last_tick = event.timestamp_ns
        self._events.setdefault(work_id, []).append(event.id)
        return event

    def events(self, work_id: str) -> tuple[Event, ...]:
        self._work(work_id)
        return tuple(self._parent(key, Event) for key in self._events.get(work_id, ()))

    def create_artifact(self, input_context_id: str, artifact_type: str, *,
                        label: str | None = None, producer_id: str | None = None,
                        initial: bool = False) -> ArtifactReference:
        """Create a reference, optionally produced by work or an initial baseline.

        A producer is fixed and registered in its output index at creation.
        Initial artifacts have no producer.
        Payloads and content identity are deliberately outside this model.
        """
        self._parent(input_context_id, InputContext)
        if initial and producer_id is not None:
            raise ValueError('Initial artifacts cannot have a producer')
        if producer_id is not None:
            producer = self._artifact_work(producer_id)
            self._same_context(producer, input_context_id)
        artifact = self._add(ArtifactReference(self._id_factory(), artifact_type,
                                                input_context_id, label, producer_id))
        if initial:
            self._initial_artifacts.setdefault(input_context_id, []).append(artifact.id)
        if producer_id is not None:
            self._outputs.setdefault(producer_id, []).append(artifact.id)
        return artifact

    def initial_artifacts(self, input_context_id: str) -> tuple[ArtifactReference, ...]:
        self._parent(input_context_id, InputContext)
        return self._artifacts(self._initial_artifacts.get(input_context_id, ()))

    def _artifacts(self, ids) -> tuple[ArtifactReference, ...]:
        return tuple(self._parent(key, ArtifactReference) for key in ids)

    def add_input(self, work_id: str, artifact_id: str) -> None:
        work = self._artifact_work(work_id)
        artifact = self._parent(artifact_id, ArtifactReference)
        self._same_context(work, artifact.input_context_id)
        if artifact_id in self._inputs.get(work_id, ()):
            raise ValueError('Duplicate artifact input')
        self._inputs.setdefault(work_id, []).append(artifact_id)
        self._consumers.setdefault(artifact_id, []).append(work_id)

    def input_artifacts(self, work_id: str) -> tuple[ArtifactReference, ...]:
        self._artifact_work(work_id)
        return self._artifacts(self._inputs.get(work_id, ()))

    def output_artifacts(self, work_id: str) -> tuple[ArtifactReference, ...]:
        self._artifact_work(work_id)
        return self._artifacts(self._outputs.get(work_id, ()))

    def execution_output_artifacts(self, execution_id: str) -> tuple[ArtifactReference, ...]:
        """Find outputs of an execution and its operations in creation order."""
        self._parent(execution_id, Execution)
        return tuple(item for item in self._entities.values()
                     if isinstance(item, ArtifactReference) and item.producer_id is not None
                     and (item.producer_id == execution_id or
                          isinstance(self._entities.get(item.producer_id), Operation)
                          and self._entities[item.producer_id].execution_id == execution_id))

    def artifact_producer(self, artifact_id: str) -> Execution | Operation | None:
        artifact = self._parent(artifact_id, ArtifactReference)
        return self._artifact_work(artifact.producer_id) if artifact.producer_id is not None else None

    def artifact_consumers(self, artifact_id: str) -> tuple[Execution | Operation, ...]:
        self._parent(artifact_id, ArtifactReference)
        return tuple(self._artifact_work(key) for key in self._consumers.get(artifact_id, ()))

    def add_dependency(self, predecessor_id: str, successor_id: str) -> None:
        """Declare predecessor → successor; neither hierarchy nor artifacts imply edges."""
        predecessor, successor = self._work(predecessor_id), self._work(successor_id)
        self._same_context(predecessor, self._context_id(successor))
        if predecessor_id == successor_id:
            raise ValueError('Self-dependency')
        if successor_id in self._successors.get(predecessor_id, ()):
            raise ValueError('Duplicate dependency')
        seen = set()
        pending = [successor_id]
        while pending:
            current = pending.pop()
            if current == predecessor_id:
                raise ValueError('Cyclic dependency')
            if current not in seen:
                seen.add(current)
                pending.extend(self._successors.get(current, ()))
        self._successors.setdefault(predecessor_id, []).append(successor_id)
        self._predecessors.setdefault(successor_id, []).append(predecessor_id)

    def predecessors(self, work_id: str) -> tuple[Execution | Iteration | Operation, ...]:
        self._work(work_id)
        return tuple(self._work(key) for key in self._predecessors.get(work_id, ()))

    def successors(self, work_id: str) -> tuple[Execution | Iteration | Operation, ...]:
        self._work(work_id)
        return tuple(self._work(key) for key in self._successors.get(work_id, ()))
