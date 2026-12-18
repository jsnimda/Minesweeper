"""In-memory organizational records for independently requested executions.

IDs are unique across entity types within a store. Creation order is retained in
child traversal. These records do not imply causality or manage live state.
"""
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from uuid import uuid4


def _now() -> datetime:
    return datetime.now(timezone.utc)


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


@dataclass(frozen=True, slots=True)
class Execution:
    id: str
    input_context_id: str
    name: str


@dataclass(frozen=True, slots=True)
class Iteration:
    id: str
    execution_id: str
    name: str


@dataclass(frozen=True, slots=True)
class Operation:
    id: str
    execution_id: str
    iteration_id: str | None
    name: str


Entity = Session | InputContext | Execution | Iteration | Operation


class ExecutionStore:
    """Create immutable records and traverse their organizational hierarchy.

    Call create_input_context once per independent acquisition, regardless of
    content. Later actions use the existing context. ID and clock suppliers can
    be injected; IDs must be nonempty strings unique across the store.
    """

    def __init__(self, *, id_factory: Callable[[], str] | None = None,
                 clock: Callable[[], datetime] = _now):
        self._id_factory = id_factory or (lambda: uuid4().hex)
        self._clock = clock
        self._entities: dict[str, Entity] = {}
        self._children: dict[str, list[str]] = {}

    def get(self, entity_id: str) -> Entity:
        """Look up a record; raise KeyError if it does not exist."""
        return self._entities[entity_id]

    def children(self, entity_id: str) -> tuple[Entity, ...]:
        """Return immediate children in creation order."""
        self.get(entity_id)
        return tuple(self._entities[key] for key in self._children[entity_id])

    def _parent(self, entity_id: str, kind: type) -> Entity:
        parent = self.get(entity_id)
        if not isinstance(parent, kind):
            raise ValueError(f'Parent {entity_id!r} must be {kind.__name__}')
        return parent

    def _add(self, entity: Entity, parent_id: str | None = None) -> Entity:
        if not isinstance(entity.id, str) or not entity.id:
            raise ValueError('Identity must be a nonempty string')
        if entity.id in self._entities:
            raise ValueError(f'Duplicate identity: {entity.id!r}')
        self._entities[entity.id] = entity
        self._children[entity.id] = []
        if parent_id is not None:
            self._children[parent_id].append(entity.id)
        return entity

    def create_session(self) -> Session:
        return self._add(Session(self._id_factory(), self._clock()))

    def create_input_context(self, session_id: str, *, source_type: str,
                             source_description: str) -> InputContext:
        self._parent(session_id, Session)
        return self._add(InputContext(self._id_factory(), session_id, self._clock(),
                                      source_type, source_description), session_id)

    def create_execution(self, input_context_id: str, name: str) -> Execution:
        self._parent(input_context_id, InputContext)
        return self._add(Execution(self._id_factory(), input_context_id, name), input_context_id)

    def create_iteration(self, execution_id: str, name: str) -> Iteration:
        self._parent(execution_id, Execution)
        return self._add(Iteration(self._id_factory(), execution_id, name), execution_id)

    def create_operation(self, parent_id: str, name: str) -> Operation:
        parent = self.get(parent_id)
        if isinstance(parent, Execution):
            execution_id, iteration_id = parent.id, None
        elif isinstance(parent, Iteration):
            execution_id, iteration_id = parent.execution_id, parent.id
        else:
            raise ValueError('Operation parent must be an Execution or Iteration')
        return self._add(Operation(self._id_factory(), execution_id, iteration_id, name), parent_id)
