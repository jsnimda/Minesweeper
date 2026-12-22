from itertools import count

import pytest

from recognition_lab.execution import ExecutionStore, Lifecycle
from recognition_lab.history.repository import HistoryRepository


def create_context(store, session):
    return store.create_input_context(session.id, source_type='image', source_description='board')


def create_work(store, context):
    execution = store.create_execution(context.id, 'run')
    iteration = store.create_iteration(execution.id, 'step')
    operation = store.create_operation(iteration.id, 'observe')
    return execution, iteration, operation


def test_readable_ids_are_independent_and_session_scoped():
    ids = count(1)
    store = ExecutionStore(id_factory=lambda: f'custom-{next(ids)}')
    session = store.create_session()
    context = create_context(store, session)
    execution, iteration, operation = create_work(store, context)
    records = (session, context, execution, iteration, operation)
    assert [record.readable_id for record in records] == [
        'SES0001', 'CTX0001', 'E0001', 'I0001', 'OP0001',
    ]
    assert [record.id for record in records] == [f'custom-{n}' for n in range(1, 6)]
    for parent, child in zip(records, records[1:]):
        assert store.children(parent.id) == (child,)
    assert (operation.execution_id, operation.iteration_id) == (execution.id, iteration.id)

    another = create_context(store, session)
    assert another.readable_id == 'CTX0002'
    assert [record.readable_id for record in create_work(store, another)] == [
        'E0002', 'I0002', 'OP0002',
    ]
    second_session = store.create_session()
    assert second_session.readable_id == 'SES0002'
    assert create_context(store, second_session).readable_id == 'CTX0001'


def test_snapshots_and_clear_preserve_readable_id_sequences():
    repository = HistoryRepository()
    store = repository.store
    session = repository.session
    context, (image,) = store.create_input_context_with_initial_artifacts(
        session.id, source_type='image', source_description='board', artifact_types=('image',),
    )
    assert context.readable_id == 'CTX0001'
    assert store.get(context.id) is context
    assert image.input_context_id == context.id
    work = create_work(store, context)
    for original in work:
        running = store.transition(original.id, Lifecycle.RUNNING)
        assert running.readable_id == original.readable_id
    for original in reversed(work):
        completed = store.transition(original.id, Lifecycle.COMPLETED)
        assert store.get(original.id) is completed
        assert completed.readable_id == original.readable_id
        assert original.status == Lifecycle.PENDING

    repository.clear()
    assert store.get(session.id) is session
    assert session.readable_id == 'SES0001'
    assert store.children(session.id) == ()
    with pytest.raises(KeyError):
        store.get(context.id)
    fresh = create_context(store, session)
    assert fresh.readable_id == 'CTX0002'
    assert [record.readable_id for record in create_work(store, fresh)] == [
        'E0002', 'I0002', 'OP0002',
    ]


def test_rejected_atomic_creation_leaves_no_context():
    ids = iter(['session', 'context', 'session', 'context', 'image'])
    store = ExecutionStore(id_factory=lambda: next(ids))
    session = store.create_session()

    def acquire():
        return store.create_input_context_with_initial_artifacts(
            session.id, source_type='image', source_description='board', artifact_types=('image',),
        )

    with pytest.raises(ValueError, match='Duplicate'):
        acquire()
    assert store.children(session.id) == ()
    context, (image,) = acquire()
    assert (context.id, image.id) == ('context', 'image')
    assert context.readable_id == 'CTX0001'


def test_readable_ids_extend_past_four_digits():
    ids = count()
    store = ExecutionStore(id_factory=lambda: str(next(ids)))
    session = store.create_session()
    for _ in range(9998):
        create_context(store, session)
    assert create_context(store, session).readable_id == 'CTX9999'
    assert create_context(store, session).readable_id == 'CTX10000'
