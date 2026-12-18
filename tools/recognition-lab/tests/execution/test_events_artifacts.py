from datetime import datetime, timezone
from itertools import count

import pytest

from recognition_lab.execution import ExecutionStore, Lifecycle


@pytest.fixture
def env():
    ticks = [10]
    ids = count()
    wall = datetime(2026, 1, 1, tzinfo=timezone.utc)
    store = ExecutionStore(id_factory=lambda: str(next(ids)), clock=lambda: wall,
                           monotonic_clock=lambda: ticks[0])
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='image', source_description='board')
    other = store.create_input_context(session.id, source_type='image', source_description='board')
    run = store.create_execution(context.id, 'recognize')
    return store, ticks, wall, context, other, run


def test_events_order_ownership_lifecycle_and_atomic_rejection(env):
    store, ticks, wall, context, other, run = env
    artifact = store.create_artifact(context.id, 'image', initial=True)
    foreign = store.create_artifact(other.id, 'image', initial=True)
    op = store.create_operation(run.id, 'recognition')
    pending = store.record_event(op.id, 'queued', artifact_ids=[artifact.id])
    store.transition(run.id, Lifecycle.RUNNING)
    store.transition(op.id, Lifecycle.RUNNING)
    running = store.record_event(op.id, 'started')
    store.transition(op.id, Lifecycle.COMPLETED)
    terminal = store.record_event(op.id, 'observed', detail='done')
    assert store.events(op.id) == (pending, running, terminal)
    assert len({pending.id, running.id, terminal.id}) == 3
    assert pending.timestamp == wall and pending.timestamp_ns == running.timestamp_ns == 10
    assert pending.artifact_ids == (artifact.id,) and store.get(pending.id) is pending
    assert store.get(op.id).status == Lifecycle.COMPLETED
    ticks[0] = 20
    with pytest.raises(ValueError):
        store.record_event(op.id, 'bad', artifact_ids=[foreign.id])
    with pytest.raises(KeyError):
        store.record_event('missing', 'bad')
    with pytest.raises(ValueError):
        store.record_event(context.id, 'bad')
    with pytest.raises(KeyError):
        store.record_event(op.id, 'bad', artifact_ids=['missing'])
    ticks[0] = 9
    with pytest.raises(ValueError, match='backwards'):
        store.record_event(op.id, 'bad')
    ticks[0] = 10
    assert store.record_event(op.id, 'equal').timestamp_ns == 10
    assert store.events(op.id)[:3] == (pending, running, terminal)


def test_artifact_production_consumption_and_contexts(env):
    store, _, _, context, other, run = env
    initial = store.create_artifact(context.id, 'image', initial=True)
    same = store.create_artifact(context.id, 'image', initial=True)
    assert initial.id != same.id and store.initial_artifacts(context.id) == (initial, same)
    assert store.artifact_producer(initial.id) is None
    recognition = store.create_operation(run.id, 'recognition')
    board = store.create_artifact(context.id, 'board', producer_id=recognition.id)
    solver = store.create_execution(context.id, 'solver')
    store.add_input(solver.id, board.id)
    analysis = store.create_artifact(context.id, 'analysis', producer_id=solver.id)
    game = store.create_execution(context.id, 'game')
    iteration = store.create_iteration(game.id, 'one')
    click = store.create_operation(iteration.id, 'click')
    store.add_input(click.id, analysis.id)
    store.add_input(game.id, analysis.id)
    assert store.output_artifacts(recognition.id) == (board,)
    assert store.input_artifacts(solver.id) == (board,)
    assert store.artifact_producer(analysis.id) == solver
    assert store.artifact_consumers(analysis.id) == (click, game)
    assert store.output_artifacts(solver.id) == (analysis,)
    with pytest.raises(ValueError):
        store.add_input(game.id, analysis.id)
    with pytest.raises(ValueError):
        store.create_artifact(other.id, 'bad', producer_id=solver.id)
    with pytest.raises(ValueError):
        store.create_artifact(context.id, 'bad', initial=True, producer_id=solver.id)
    with pytest.raises(ValueError):
        store.add_input(iteration.id, analysis.id)
    foreign = store.create_artifact(other.id, 'foreign')
    with pytest.raises(ValueError):
        store.add_input(game.id, foreign.id)
    assert store.artifact_consumers(analysis.id) == (click, game)
    assert store.output_artifacts(game.id) == ()


def test_explicit_causality_validation_and_order(env):
    store, _, _, context, other, run = env
    one = store.create_iteration(run.id, 'one')
    two = store.create_iteration(run.id, 'two')
    next_run = store.create_execution(context.id, 'next')
    foreign = store.create_execution(other.id, 'foreign')
    store.add_dependency(one.id, two.id)
    store.add_dependency(two.id, next_run.id)
    store.add_dependency(one.id, next_run.id)
    assert store.successors(one.id) == (two, next_run)
    assert store.predecessors(next_run.id) == (two, one)
    assert store.predecessors(run.id) == ()
    for a, b in [(one.id, one.id), (one.id, two.id), (next_run.id, one.id),
                 (one.id, foreign.id), (context.id, one.id)]:
        with pytest.raises(ValueError):
            store.add_dependency(a, b)
    with pytest.raises(KeyError):
        store.add_dependency(one.id, 'missing')
    assert store.successors(one.id) == (two, next_run)
    assert store.predecessors(one.id) == ()


def test_duplicate_artifact_identity_preserves_producer_and_output_index():
    ids = iter(['session', 'context', 'first', 'second', 'artifact', 'artifact'])
    store = ExecutionStore(id_factory=lambda: next(ids))
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='image', source_description='image')
    first = store.create_execution(context.id, 'first')
    second = store.create_execution(context.id, 'second')
    artifact = store.create_artifact(context.id, 'board', producer_id=first.id)
    with pytest.raises(ValueError, match='Duplicate identity'):
        store.create_artifact(context.id, 'different', producer_id=second.id)
    assert store.get(artifact.id) is artifact
    assert store.artifact_producer(artifact.id) is first
    assert store.output_artifacts(first.id) == (artifact,)
    assert store.output_artifacts(second.id) == ()
