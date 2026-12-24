"""Measured trace semantics, independent of GUI and inference dependencies."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
from dataclasses import FrozenInstanceError
from threading import Barrier
from types import SimpleNamespace

import pytest

from recognition_lab.diagnostics.performance_tree import trace_node
from recognition_lab.recognition.pipeline import Pipeline, Settings
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.recognition.trace import TraceRecorder, trace_context, trace_scope, traced_job


def test_detached_span_crosses_contexts_without_changing_implicit_parent():
    recorder = TraceRecorder()
    with recorder.span('root') as root:
        detached = recorder.span('scheduled work', parent_id=root, detached=True)
        scheduled = detached.__enter__()
        with recorder.span('before callback'):
            pass

        def callback():
            with recorder.span('callback', parent_id=scheduled):
                with recorder.span('callback child'):
                    pass
            detached.__exit__(None, None, None)

        Context().run(callback)
        with recorder.span('after callback'):
            pass

    spans = {span.name: span for span in recorder.snapshot().spans}
    assert spans['scheduled work'].parent_id == root
    assert spans['before callback'].parent_id == spans['after callback'].parent_id == root
    assert spans['callback'].parent_id == scheduled
    assert spans['callback child'].parent_id == spans['callback'].id


def test_trace_context_restores_recorder_and_parent_for_nested_scopes():
    outer, inner = TraceRecorder(), TraceRecorder()
    with inner.span('inner parent', detached=True) as inner_parent:
        with outer.span('outer root') as outer_root:
            with trace_context(outer, outer_root):
                with trace_scope('outer before'):
                    pass
                with trace_context(inner, inner_parent):
                    with trace_scope('inner child'):
                        pass
                with trace_scope('outer after'):
                    pass

    outer_spans = outer.snapshot().spans
    assert [span.name for span in outer_spans] == ['outer root', 'outer before', 'outer after']
    assert all(span.parent_id == outer_root for span in outer_spans[1:])
    inner_spans = inner.snapshot().spans
    assert [span.name for span in inner_spans] == ['inner parent', 'inner child']
    assert inner_spans[1].parent_id == inner_parent


def test_trace_context_restores_previous_scope_after_failure():
    outer, inner = TraceRecorder(), TraceRecorder()
    with inner.span('inner parent', detached=True) as inner_parent:
        with outer.span('outer root') as outer_root:
            with trace_context(outer, outer_root):
                with pytest.raises(ValueError, match='boom'):
                    with trace_context(inner, inner_parent):
                        with trace_scope('inner failed'):
                            raise ValueError('boom')
                with trace_scope('outer recovered'):
                    pass

    outer_spans = outer.snapshot().spans
    assert [span.name for span in outer_spans] == ['outer root', 'outer recovered']
    assert outer_spans[1].parent_id == outer_root
    inner_spans = inner.snapshot().spans
    assert [span.name for span in inner_spans] == ['inner parent', 'inner failed']
    assert inner_spans[1].parent_id == inner_parent
    assert inner_spans[1].status == 'failed'


def test_nested_timestamps_failure_and_immutable_snapshot(monkeypatch):
    ticks = iter(range(0, 100_000_000, 1_000_000))
    monkeypatch.setattr('recognition_lab.recognition.trace.perf_counter_ns', lambda: next(ticks))
    recorder = TraceRecorder()
    with recorder.span('root') as root:
        with recorder.span('first', inputs=5, passes=1, device='mps'):
            pass
        with pytest.raises(ValueError):
            with recorder.span('second'):
                raise ValueError('failure')
        with pytest.raises(RuntimeError, match='active'):
            recorder.snapshot()
    trace = recorder.snapshot()
    parent, first, second = trace.spans
    assert parent.id == root and first.parent_id == second.parent_id == root
    assert (parent.start_ns, parent.end_ns) == (0, 5_000_000)
    assert trace.offset_ms(first) == 1 and first.duration_ms == 1
    assert first.end_ns <= second.start_ns and second.duration_ms == 1
    assert (first.inputs, first.passes, first.device) == (5, 1, 'mps')
    assert second.status == 'failed' and second.error_type == 'ValueError'
    with pytest.raises(FrozenInstanceError):
        first.end_ns = 0


def test_overlapping_threads_record_real_shared_clock_intervals():
    recorder = TraceRecorder()
    barrier = Barrier(2)
    def task(parent):
        with recorder.span('worker', parent_id=parent):
            barrier.wait(timeout=5)
            barrier.wait(timeout=5)
    with recorder.span('root') as parent:
        with ThreadPoolExecutor(max_workers=2) as executor:
            jobs = [executor.submit(task, parent) for _ in range(2)]
            for job in jobs:
                job.result(timeout=10)
    root, a, b = recorder.snapshot().spans
    assert a.thread_id != b.thread_id
    assert a.parent_id == b.parent_id == root.id
    assert max(a.start_ns, b.start_ns) < min(a.end_ns, b.end_ns)
    assert root.start_ns <= min(a.start_ns, b.start_ns) < max(a.end_ns, b.end_ns) <= root.end_ns


def test_job_context_resets_after_failure_and_nested_calls_share_one_trace():
    @traced_job('inner', lambda value, trace: (value, trace))
    def inner(fail):
        with trace_scope('work'):
            if fail:
                raise ValueError('bad')
        return 'value'

    @traced_job('outer', lambda value, trace: (value, trace))
    def outer(fail):
        return inner(fail)

    with pytest.raises(ValueError):
        outer(True)
    value, trace = outer(False)
    assert value == 'value'
    assert [span.name for span in trace.spans] == ['outer', 'inner', 'work']
    value, standalone = inner(False)
    assert standalone.id != trace.id and standalone.root.name == 'inner'
    assert [span.parent_id for span in standalone.spans] == [None, standalone.root.id]


def test_partial_run_all_trace_and_skipped_stage_accounting():
    pipeline = Pipeline()
    pipeline.yolo_id, pipeline.phase_id, pipeline.numeric_id = 1, 2, 4
    result = RecognitionResult([Detection('timer', 1., (0, 0, 10, 10))])
    pipeline.detect = lambda *args: result
    def fail(*args):
        raise ValueError('failed stage')
    pipeline.geometry = pipeline.recognize_numeric = fail
    output = pipeline.run_all(object(), Settings(), pipeline.model_ids(), 4)
    trace = output.result.execution_trace
    assert output.result is result and trace.root.name == 'Run All'
    assert output.geometry_error and output.numeric_errors
    assert [(span.name, span.status) for span in trace.spans] == [
        ('Run All', 'completed'), ('Detection stage', 'completed'), ('Geometry stage', 'failed'),
        ('Numeric recognition stage', 'completed'), ('timer (detection 1)', 'failed')]
    assert not any('Cell' in span.name for span in trace.spans)
    assert trace.root.duration_ms >= output.result.run_performance.total_ms


def test_operation_tree_preserves_trace_identity():
    def make(name):
        recorder = TraceRecorder()
        with recorder.span(name):
            with recorder.span('model (host call)', inputs=3, passes=1):
                pass
        return recorder.snapshot()
    a = make('Detection API')
    node = trace_node(a)
    assert node.trace_id == a.id and node.span_id == a.root.id
    child = node.children[0]
    assert child.span_id == a.spans[1].id and child.inputs == 3 and child.passes == 1
    assert dict(child.details)['Start offset'].endswith(' ms')
    assert 'not GPU kernel time' in child.description


def test_geometry_output_retains_detection_only_trace_not_prior_run_all():
    def make(name):
        recorder = TraceRecorder()
        with recorder.span(name):
            pass
        return recorder.snapshot()
    pipeline = Pipeline()
    trace = make('Detection API')
    detected = RecognitionResult(execution_trace=trace, detection_trace=trace)
    geometry = pipeline._geometry_output(detected, Settings(), 'cpu')
    assert geometry.detection_trace is detected.execution_trace
    geometry.execution_trace = make('Geometry API')
    rerun = pipeline._geometry_output(geometry, Settings(), 'cpu')
    assert rerun.detection_trace is detected.execution_trace
    old_all = RecognitionResult(execution_trace=make('Run All'))
    assert pipeline._geometry_output(old_all, Settings(), 'cpu').detection_trace is None
