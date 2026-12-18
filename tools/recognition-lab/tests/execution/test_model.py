from datetime import datetime, timezone
from itertools import count

import pytest

from recognition_lab.execution import ExecutionStore


def test_hierarchy_and_independent_acquisitions():
    ids = count(1)
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = ExecutionStore(id_factory=lambda: str(next(ids)), clock=lambda: now)
    session = store.create_session()
    first = store.create_input_context(session.id, source_type='image', source_description='board.png')
    second = store.create_input_context(session.id, source_type='image', source_description='board.png')
    run = store.create_execution(first.id, 'Run All')
    play = store.create_execution(first.id, 'Play')
    direct = store.create_operation(run.id, 'Recognition')
    direct_play = store.create_operation(play.id, 'Setup')
    one = store.create_iteration(play.id, 'Iteration 1')
    two = store.create_iteration(play.id, 'Iteration 2')
    op = store.create_operation(one.id, 'Capture')
    assert [session.id, first.id, second.id, run.id] == ['1', '2', '3', '4']
    assert first != second and first.created_at == session.created_at == now
    assert store.children(session.id) == (first, second)
    assert store.children(first.id) == (run, play)
    assert store.children(run.id) == (direct,)
    assert store.children(play.id) == (direct_play, one, two)
    assert store.children(one.id) == (op,)
    assert store.children(two.id) == ()
    assert op.execution_id == play.id and op.iteration_id == one.id
    assert direct.iteration_id is None and store.get(op.id) is op


def test_invalid_parents_and_duplicate_ids_do_not_modify_hierarchy():
    ids = iter(['s', 'context', 'run', 'run'])
    store = ExecutionStore(id_factory=lambda: next(ids))
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='screen', source_description='Screen')
    run = store.create_execution(context.id, 'Run')
    with pytest.raises(ValueError, match='Duplicate'):
        store.create_iteration(run.id, 'duplicate')
    with pytest.raises(KeyError):
        store.create_execution('missing', 'Run')
    with pytest.raises(ValueError):
        store.create_iteration(context.id, 'wrong parent')
    with pytest.raises(ValueError):
        store.create_operation(session.id, 'wrong parent')
    with pytest.raises(KeyError):
        store.children('missing')
    assert store.children(run.id) == ()
    assert store.get(run.id) is run
