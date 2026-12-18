from datetime import datetime, timedelta, timezone
from itertools import count

import pytest

from recognition_lab.execution import ExecutionStore, Lifecycle, OccurrenceTiming
from recognition_lab.history.trace_timing import occurrence_from_trace_span
from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan


def span(identity, parent, start, end, thread=10):
    return TraceSpan(identity, parent, 'stage', start, end, thread, f'thread-{thread}', 'completed')


def test_retrospective_occurrence_preserves_trace_overlap_and_recording_time():
    tick = [1000]
    wall = [datetime(2026, 1, 1, tzinfo=timezone.utc)]
    ids = count()
    store = ExecutionStore(id_factory=lambda: str(next(ids)), clock=lambda: wall[0], monotonic_clock=lambda: tick[0])
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='image', source_description='image')
    execution = store.create_execution(context.id, 'run')
    parent = store.create_operation(execution.id, 'parent')
    left = store.create_operation(execution.id, 'left', parent_operation_id=parent.id)
    right = store.create_operation(execution.id, 'right', parent_operation_id=parent.id)
    root_span, left_span, right_span = span(0, None, 100, 300), span(1, 0, 120, 230), span(2, 0, 150, 280, 11)
    trace = ExecutionTrace('trace', (root_span, left_span, right_span))
    tick[0] = 1100
    recorded_parent = store.record_operation_occurrence(parent.id, occurrence_from_trace_span(trace, root_span, category='inference'))
    wall[0] -= timedelta(days=1)
    tick[0] = 1200
    recorded_left = store.record_operation_occurrence(left.id, occurrence_from_trace_span(trace, left_span, category='inference'))
    tick[0] = 1300
    recorded_right = store.record_operation_occurrence(right.id, occurrence_from_trace_span(trace, right_span, category='inference'))
    assert parent.occurrence is None and store.get(parent.id) == recorded_parent
    assert recorded_left.occurrence.recorded_at == wall[0] and recorded_left.occurrence.recorded_ns == 1200
    assert recorded_left.occurrence.occurrence.start_ns == 120
    assert recorded_left.occurrence.occurrence.duration_ns == 110
    assert recorded_left.occurrence.occurrence.parent_span_id == root_span.id
    assert recorded_right.occurrence.occurrence.start_ns < recorded_left.occurrence.occurrence.end_ns
    assert recorded_left.occurrence.occurrence.category == recorded_right.occurrence.occurrence.category
    assert recorded_left.occurrence.occurrence.thread_id != recorded_right.occurrence.occurrence.thread_id
    assert recorded_parent.occurrence.occurrence.duration_ns == 200
    assert recorded_parent.status == Lifecycle.PENDING and recorded_parent.started_ns is None
    assert recorded_parent.occurrence.occurrence.clock_domain == 'python.perf_counter_ns'
    with pytest.raises(ValueError):
        store.record_operation_occurrence(parent.id, occurrence_from_trace_span(trace, root_span))
    assert store.get(parent.id) is recorded_parent


@pytest.mark.parametrize('changes', [
    {'start_ns': -1}, {'start_ns': True}, {'end_ns': 9}, {'end_ns': 10.0},
    {'clock_domain': ''}, {'trace_id': ''}, {'span_id': -1}, {'parent_span_id': 2},
    {'category': 7}, {'thread_id': False},
])
def test_invalid_occurrences_rejected(changes):
    values = dict(clock_domain='clock', start_ns=10, end_ns=20, trace_id='trace', span_id=2, parent_span_id=1)
    values.update(changes)
    with pytest.raises(ValueError):
        OccurrenceTiming(**values)


def test_failed_import_preserves_clock_and_lifecycle_validation():
    tick = [100]
    store = ExecutionStore(monotonic_clock=lambda: tick[0])
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='image', source_description='test')
    run = store.create_execution(context.id, 'run')
    operation = store.create_operation(run.id, 'stage')
    trace = ExecutionTrace('trace', (span(0, None, 1, 2),))
    with pytest.raises(ValueError):
        occurrence_from_trace_span(trace, span(0, None, 1, 2))
    tick[0] = 99
    with pytest.raises(ValueError, match='backwards'):
        store.record_operation_occurrence(operation.id, occurrence_from_trace_span(trace, trace.root))
    assert store.get(operation.id) is operation
    tick[0] = 100
    store.transition(run.id, Lifecycle.RUNNING)
    store.transition(operation.id, Lifecycle.RUNNING)
    store.transition(operation.id, Lifecycle.COMPLETED)
    store.transition(run.id, Lifecycle.COMPLETED)
    updated = store.record_operation_occurrence(operation.id, occurrence_from_trace_span(trace, trace.root))
    assert updated.status == Lifecycle.COMPLETED and updated.started_ns == 100
    with pytest.raises(ValueError):
        store.transition(operation.id, Lifecycle.RUNNING)
