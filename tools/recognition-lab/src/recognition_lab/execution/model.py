"""UI-independent, in-memory execution records and organizational hierarchy.

Records returned by the store are immutable snapshots. After a transition, get()
(or children()) returns the new snapshot; previously returned objects stay valid.
IDs and organizational child order remain stable. No causality is implied.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from enum import Enum
from time import monotonic_ns
from types import MappingProxyType
from typing import TypeVar
from uuid import uuid4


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


@dataclass(frozen=True, slots=True)
class InputContext:
    id: str
    session_id: str
    created_at: datetime
    source_type: str
    source_description: str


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

    @property
    def duration_ns(self) -> int | None:
        """Elapsed monotonic time for started, finished work; otherwise None."""
        if self.started_ns is None or self.finished_ns is None:
            return None
        return self.finished_ns - self.started_ns


@dataclass(frozen=True, slots=True)
class Execution(Work):
    id: str
    input_context_id: str
    name: str
    configuration: ConfigurationSnapshot | None = None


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


Entity = Session | InputContext | Execution | Iteration | Operation
T = TypeVar('T', bound=Entity)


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
        self._children: dict[str, list[str]] = {}

    def get(self, entity_id: str) -> Entity:
        return self._entities[entity_id]

    def children(self, entity_id: str) -> tuple[Entity, ...]:
        """Immediate organizational children in creation order, not span children."""
        self.get(entity_id)
        return tuple(self._entities[key] for key in self._children[entity_id])

    def _parent(self, entity_id: str, kind: type[T]) -> T:
        parent = self.get(entity_id)
        if not isinstance(parent, kind):
            raise ValueError(f'Parent {entity_id!r} must be {kind.__name__}')
        return parent

    def _add(self, entity: T, parent_id: str | None = None) -> T:
        if not isinstance(entity.id, str) or not entity.id:
            raise ValueError('Identity must be a nonempty string')
        if entity.id in self._entities:
            raise ValueError(f'Duplicate identity: {entity.id!r}')
        if isinstance(entity, Work):
            self._last_tick = entity.created_ns
        self._entities[entity.id] = entity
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
