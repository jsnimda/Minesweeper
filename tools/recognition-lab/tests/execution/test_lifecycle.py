from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from recognition_lab.execution import ConfigurationSnapshot, ExecutionStore, Lifecycle as L, Outcome


class Clocks:
    wall = datetime(2026, 1, 1, tzinfo=timezone.utc)
    tick = 100

    def now(self):
        return self.wall

    def monotonic(self):
        return self.tick


def setup():
    clocks = Clocks()
    ids = count()
    store = ExecutionStore(id_factory=lambda: str(next(ids)), clock=clocks.now,
                           monotonic_clock=clocks.monotonic)
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='screen', source_description='screen')
    run = store.create_execution(context.id, 'run')
    return store, clocks, run


def test_lifecycle_constraints_snapshots_and_domain_outcomes():
    store, clock, run = setup()
    iteration = store.create_iteration(run.id, 'iteration')
    operation = store.create_operation(iteration.id, 'validation')
    with pytest.raises(ValueError):
        store.transition(operation.id, L.RUNNING)
    with pytest.raises(ValueError):
        store.transition(run.id, L.COMPLETED)
    store.transition(run.id, L.RUNNING)
    store.transition(iteration.id, L.RUNNING)
    store.transition(operation.id, L.RUNNING)
    with pytest.raises(ValueError):
        store.transition(run.id, L.FAILED)
    with pytest.raises(ValueError):
        store.transition(iteration.id, L.CANCELLED)
    rejected = store.transition(operation.id, L.COMPLETED, outcome=Outcome('rejected'))
    assert rejected.status == L.COMPLETED and rejected.outcome.code == 'rejected'
    assert operation.status == L.PENDING and store.get(operation.id) is rejected
    store.transition(iteration.id, L.COMPLETED)
    failed = store.transition(run.id, L.FAILED, outcome=Outcome('exception'))
    assert failed.id == run.id and store.get(operation.id) is rejected
    with pytest.raises(ValueError):
        store.transition(run.id, L.RUNNING)
    with pytest.raises(ValueError):
        store.create_iteration(run.id, 'later')


def test_cancellation_and_skipped_work_preserve_children():
    store, _, run = setup()
    store.transition(run.id, L.RUNNING)
    one = store.create_iteration(run.id, 'one')
    store.transition(one.id, L.RUNNING)
    done = store.transition(one.id, L.COMPLETED, outcome=Outcome('inconsistent'))
    two = store.create_iteration(run.id, 'two')
    store.transition(two.id, L.RUNNING)
    store.transition(two.id, L.CANCELLED, outcome=Outcome('budget_exhausted'))
    pending = store.create_operation(run.id, 'pending')
    store.transition(pending.id, L.SKIPPED)
    store.transition(run.id, L.CANCELLED)
    assert store.get(one.id) == done
    assert store.get(two.id).status == L.CANCELLED
    with pytest.raises(ValueError):
        store.transition(pending.id, L.COMPLETED)


def test_timing_overlap_nesting_and_wall_clock_adjustment():
    store, clock, run = setup()
    a = store.create_operation(run.id, 'a', category='capture', thread_id='worker')
    b = store.create_operation(run.id, 'b', category='capture', thread_id='other', parent_operation_id=a.id)
    assert store.get(run.id).duration_ns is None
    store.transition(run.id, L.RUNNING)
    store.transition(a.id, L.RUNNING)
    clock.tick = 110
    store.transition(b.id, L.RUNNING)
    assert store.get(b.id).duration_ns is None
    with pytest.raises(ValueError):
        store.transition(a.id, L.COMPLETED)
    clock.wall -= timedelta(days=1)
    clock.tick = 130
    b_done = store.transition(b.id, L.COMPLETED)
    clock.tick = 140
    a_done = store.transition(a.id, L.COMPLETED)
    clock.tick = 150
    run_done = store.transition(run.id, L.COMPLETED)
    assert (a_done.duration_ns, b_done.duration_ns, run_done.duration_ns) == (40, 20, 50)
    assert run_done.finished_at < run_done.started_at
    assert a_done.category == b_done.category and a_done.thread_id != b_done.thread_id
    assert store.children(run.id) == (a_done, b_done)
    assert b_done.parent_operation_id == a.id


def test_invalid_nested_scope_and_backwards_clock():
    store, clock, run = setup()
    iteration = store.create_iteration(run.id, 'one')
    op = store.create_operation(run.id, 'outer')
    with pytest.raises(ValueError):
        store.create_operation(iteration.id, 'wrong', parent_operation_id=op.id)
    with pytest.raises(ValueError):
        store.create_operation(run.id, 'wrong', parent_operation_id=iteration.id)
    store.transition(run.id, L.RUNNING)
    store.transition(iteration.id, L.SKIPPED)
    store.transition(op.id, L.SKIPPED)
    clock.tick = 99
    with pytest.raises(ValueError, match='backwards'):
        store.transition(run.id, L.COMPLETED)
    assert store.get(run.id).status == L.RUNNING


def test_configuration_is_deeply_immutable_and_rejects_unsupported_values():
    original = {'model': {'sizes': [1, {'enabled': True}]}, 'x': None}
    snapshot = ConfigurationSnapshot(original)
    original['model']['sizes'][1]['enabled'] = False
    original['model']['sizes'].append(3)
    assert snapshot.values['model']['sizes'] == (1, {'enabled': True})
    with pytest.raises(TypeError):
        snapshot.values['model']['sizes'][1]['enabled'] = False
    store, _, run = setup()
    context_id = run.input_context_id
    other = store.create_execution(context_id, 'configured', configuration=snapshot)
    assert store.get(other.id).configuration is snapshot
    for value in ({'bad': set()}, {'bad': object()}, {1: 'bad'}):
        with pytest.raises(TypeError):
            ConfigurationSnapshot(value)
    cyclic = []
    cyclic.append(cyclic)
    with pytest.raises(ValueError):
        ConfigurationSnapshot({'bad': cyclic})


def test_pending_descendants_require_explicit_resolution():
    store, _, run = setup()
    iteration = store.create_iteration(run.id, 'pending')
    op = store.create_operation(iteration.id, 'pending')
    store.transition(run.id, L.RUNNING)
    direct = store.create_operation(run.id, 'direct')
    store.transition(direct.id, L.RUNNING)
    completed = store.transition(direct.id, L.COMPLETED)
    before = store.get(run.id)
    with pytest.raises(ValueError, match='pending or running'):
        store.transition(run.id, L.FAILED)
    with pytest.raises(ValueError, match='pending or running'):
        store.transition(iteration.id, L.SKIPPED)
    assert store.get(run.id) is before
    assert store.children(iteration.id) == (op,)
    store.transition(op.id, L.SKIPPED)
    store.transition(iteration.id, L.CANCELLED)
    store.transition(run.id, L.FAILED)
    assert store.get(direct.id) is completed
    with pytest.raises(ValueError, match='terminal'):
        store.create_operation(run.id, 'late')
    with pytest.raises(ValueError, match='terminal'):
        store.create_operation(iteration.id, 'late')


def test_nested_operation_creation_requires_open_span():
    store, _, run = setup()
    outer = store.create_operation(run.id, 'outer')
    store.transition(run.id, L.RUNNING)
    store.transition(outer.id, L.RUNNING)
    store.transition(outer.id, L.COMPLETED)
    before = store.children(run.id)
    with pytest.raises(ValueError, match='terminal'):
        store.create_operation(run.id, 'late', parent_operation_id=outer.id)
    assert store.children(run.id) == before


def test_global_monotonic_validation_is_atomic_and_allows_equal_ticks():
    store, clock, run = setup()
    first = store.create_operation(run.id, 'first')
    store.transition(run.id, L.RUNNING)
    store.transition(first.id, L.RUNNING)
    clock.tick = 110
    store.transition(first.id, L.COMPLETED)
    children = store.children(run.id)
    clock.tick = 105
    with pytest.raises(ValueError, match='backwards'):
        store.create_operation(run.id, 'backwards')
    with pytest.raises(ValueError, match='backwards'):
        store.transition(run.id, L.COMPLETED)
    assert store.children(run.id) == children
    assert store.get(run.id).status == L.RUNNING
    for invalid in (None, 1.5, True, '120'):
        clock.tick = invalid
        with pytest.raises(ValueError, match='integer'):
            store.create_iteration(run.id, 'invalid')
        assert store.children(run.id) == children
    clock.tick = 110
    second = store.create_operation(run.id, 'equal')
    store.transition(second.id, L.RUNNING)
    finished = store.transition(second.id, L.COMPLETED)
    completed_run = store.transition(run.id, L.COMPLETED)
    assert finished.duration_ns == 0
    assert completed_run.started_ns <= finished.started_ns <= finished.finished_ns <= completed_run.finished_ns
