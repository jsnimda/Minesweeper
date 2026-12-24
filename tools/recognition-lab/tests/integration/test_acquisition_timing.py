from contextlib import nullcontext
from itertools import count
from types import SimpleNamespace

import pytest
from PySide6.QtCore import QRect, Qt
from PySide6.QtGui import QImage

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import CaptureProvenance
from recognition_lab.recognition import trace
from tests.integration.test_capture_continuation import window
from tests.integration.test_live_performance import measurement
from tests.integration.test_mss_reuse import desktop
from tests.integration.test_performance_panel import find
from tests.integration.test_timeline_panel import click_span


def install_qt(window):
    qimage = QImage(32, 20, QImage.Format.Format_RGBA8888)
    qimage.fill(0)

    class Screen:
        def __init__(self):
            self.grabs = 0

        def geometry(self):
            return QRect(0, 0, 32, 20)

        def grabWindow(self, *args):
            self.grabs += 1
            return SimpleNamespace(isNull=lambda: False, toImage=lambda: qimage)

        def name(self):
            return 'Test display'

        def devicePixelRatio(self):
            return 1.0

    fake = Screen()
    window.monitor.setItemData(window.monitor.currentIndex(), fake)
    return fake


def walk_nodes(roots):
    for node in roots:
        yield node
        yield from walk_nodes(node.children)


@pytest.mark.parametrize('mode', ['fresh_mss', 'persistent_mss', 'qt'])
def test_manual_capture_exposes_acquisition_children_everywhere(app, window, desktop, monkeypatch, mode):
    ticks = count(1)
    monkeypatch.setattr(trace, 'perf_counter_ns', lambda: next(ticks) * 1_000_000)

    if mode == 'qt':
        screen = install_qt(window)
        expected = ['Qt screen grab', 'Qt RGB conversion']
        parent_ms = 5.0
        persistent = None
    else:
        _, instances = desktop
        window.backend.setCurrentText('MSS')
        if mode == 'persistent_mss':
            window.show_configuration()
            window.reuse_mss.setChecked(True)
            window.apply_mss_reuse.click()
            window.configuration_dialog.close()
            persistent = instances[-1]
            expected = ['MSS grab', 'MSS RGB conversion']
            parent_ms = 5.0
        else:
            expected = ['MSS initialization', 'MSS grab', 'MSS RGB conversion', 'MSS closure']
            parent_ms = 9.0

    window.show()
    window.capture(False)

    if mode == 'qt':
        assert screen.grabs == 1
    else:
        acquisitions = [instance for instance in instances if instance.rects]
        assert len(acquisitions) == 1 and acquisitions[0].rects
        if mode == 'fresh_mss':
            assert acquisitions[0].closed
        else:
            assert acquisitions[0] is persistent and not persistent.closed

    frame = window.session.frame
    assert frame.capture.backend == ('Qt' if mode == 'qt' else 'MSS')
    assert frame.metadata.capture_duration_ms is not None
    assert frame.metadata.capture_duration_ms >= 0

    panel = window.performance_panel
    root, = panel._roots
    assert root.label.startswith('Capture Screen')
    acquire = next(child for child in root.children if child.label == 'Acquire screen')
    assert [child.label for child in acquire.children] == expected
    assert all(child.duration_ms == 1.0 for child in acquire.children)
    assert acquire.duration_ms == parent_ms
    assert sum(child.duration_ms for child in acquire.children) != acquire.duration_ms
    assert all(child.trace_id == root.trace_id and child.span_id is not None
               for child in acquire.children)

    retained, = panel._traces
    by_id = {span.id: span for span in retained.spans}
    acquire_span = next(span for span in retained.spans if span.name == 'Acquire screen')
    for node in acquire.children:
        child_span = by_id[node.span_id]
        assert child_span.parent_id == acquire_span.id
        assert acquire_span.start_ns <= child_span.start_ns <= child_span.end_ns <= acquire_span.end_ns

    item = find(panel.tree, 'Acquire screen')
    assert item.childCount() == len(expected)
    assert [item.child(index).text(0) for index in range(item.childCount())] == expected

    timeline = window.diagnostics_panel.timeline
    window.diagnostics_panel.setCurrentWidget(timeline)
    window.resizeDocks([window.diagnostics_dock], [350], Qt.Orientation.Vertical)
    app.processEvents()
    child_label = expected[1]
    child_node = next(node for node in acquire.children if node.label == child_label)
    click_span(timeline.canvas, child_node.span_id)
    assert timeline.selected_identity == (retained.id, child_node.span_id)
    assert panel.tree.currentItem().text(0) == child_label
    assert panel.tree.currentItem().parent().text(0) == 'Acquire screen'
    assert measurement(window, 'Wall time') == '1.000 ms'

    execution_id = window.history_recorder.acquisition_execution_id
    assert execution_id is not None
    context = window.history_recorder.current_context
    store = window.history_recorder.repository.store
    execution_record, = store.children(context.id)
    operations = store.children(execution_record.id)
    root_operation = next(operation for operation in operations if operation.parent_operation_id is None)
    acquire_operation = next(operation for operation in operations if operation.name == 'Acquire screen')
    assert acquire_operation.parent_operation_id == root_operation.id
    assert [operation.name for operation in operations
            if operation.parent_operation_id == acquire_operation.id] == expected
    window.history_panel.select_record(execution_id)
    assert panel.historical
    historical_names = [(span.name, span.duration_ms)
                        for value in panel._traces for span in value.spans]
    for name in expected:
        assert any(span_name.startswith(name + ' ·') and duration == 1.0
                   for span_name, duration in historical_names)
    historical_nodes = list(walk_nodes(panel._roots))
    for name in expected:
        assert any(node.label.startswith(name)
                   and node.trace_id is not None
                   and node.measurement == 'Measured host span (inclusive)'
                   and node.duration_ms == 1.0
                   for node in historical_nodes)
    timeline_names = [(span.name, span.duration_ms)
                      for value in timeline._traces for span in value.spans]
    for name in expected:
        assert any(span_name.startswith(name + ' ·') and duration == 1.0
                   for span_name, duration in timeline_names)
    window.history_panel.return_to_live()


def test_persistent_mss_failure_records_actual_closure_then_fresh_fallback(window, desktop, monkeypatch):
    ticks = count(1)
    monkeypatch.setattr(trace, 'perf_counter_ns', lambda: next(ticks) * 1_000_000)
    _, instances = desktop
    window.backend.setCurrentText('MSS')
    window.show_configuration()
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    window.configuration_dialog.close()
    persistent = instances[-1]

    recorders = []

    def make_recorder():
        recorder = trace.TraceRecorder()
        recorders.append(recorder)
        return recorder

    monkeypatch.setattr(ui, 'TraceRecorder', make_recorder)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))
    persistent.fail = True
    window.capture(False)

    assert len(warnings) == 1
    assert persistent.closed and window._mss_instance is None and window.reuse_mss.isChecked()
    assert window.performance_panel._roots == ()
    first, = recorders
    spans = first.snapshot().spans
    by_name = {span.name: span for span in spans}
    acquire = by_name['Acquire screen']
    assert acquire.status == 'failed'
    assert 'MSS initialization' not in by_name and 'MSS RGB conversion' not in by_name
    grab, closure = by_name['MSS grab'], by_name['MSS closure']
    assert grab.status == 'failed' and grab.error_type == 'RuntimeError'
    assert closure.status == 'completed'
    assert grab.parent_id == closure.parent_id == acquire.id
    assert acquire.start_ns <= closure.start_ns <= closure.end_ns <= acquire.end_ns
    assert grab.duration_ms == closure.duration_ms == 1.0

    window.capture(False)
    assert len(warnings) == 1
    assert len(recorders) == 2
    acquisitions = [instance for instance in instances if instance.rects]
    assert len(acquisitions) == 2
    fresh = acquisitions[-1]
    assert fresh is not persistent and fresh.closed
    second = recorders[-1].snapshot()
    child_names = [span.name for span in second.spans if span.parent_id is not None
                   and span.name in ('MSS initialization', 'MSS grab',
                                     'MSS RGB conversion', 'MSS closure')]
    assert child_names == ['MSS initialization', 'MSS grab', 'MSS RGB conversion', 'MSS closure']
    assert all(span.status == 'completed' for span in second.spans)
    assert window.performance_panel._roots


def test_manual_capture_uses_only_its_trace_and_restores_outer_context(window, desktop, monkeypatch):
    ticks = count(1)
    monkeypatch.setattr(trace, 'perf_counter_ns', lambda: next(ticks) * 1_000_000)
    window.backend.setCurrentText('MSS')
    outer = trace.TraceRecorder()
    with outer.span('Outer work') as outer_root:
        with trace.trace_context(outer, outer_root):
            window.capture(False)
            with trace.trace_scope('Outer after capture'):
                pass

    outer_spans = outer.snapshot().spans
    assert [span.name for span in outer_spans] == ['Outer work', 'Outer after capture']
    assert outer_spans[1].parent_id == outer_root
    retained, = window.performance_panel._traces
    assert retained.root.name == 'Capture Screen'
    assert 'Outer work' not in {span.name for span in retained.spans}
    assert 'Outer after capture' not in {span.name for span in retained.spans}
    acquire = next(span for span in retained.spans if span.name == 'Acquire screen')
    assert sorted(span.name for span in retained.spans
                  if span.parent_id == acquire.id) == sorted([
        'MSS initialization', 'MSS grab', 'MSS RGB conversion', 'MSS closure',
    ])


def test_gameplay_recapture_does_not_activate_manual_acquisition_tracing(window, desktop, monkeypatch):
    monitor, instances = desktop
    window.backend.setCurrentText('MSS')
    window.show_configuration()
    window.reuse_mss.setChecked(True)
    window.apply_mss_reuse.click()
    window.configuration_dialog.close()
    persistent = instances[-1]
    observed = []
    original_grab = persistent.grab

    def grab(rect):
        observed.append(trace._current.get())
        return original_grab(rect)

    monkeypatch.setattr(persistent, 'grab', grab)
    monkeypatch.setattr(ui, 'TraceRecorder',
                        lambda: pytest.fail('gameplay capture must not create an acquisition trace'))
    bounds = (monitor['left'], monitor['top'], monitor['width'], monitor['height'])
    gameplay = window.gameplay_controller
    gameplay.frame = SimpleNamespace(capture=CaptureProvenance('MSS', bounds, None, True))
    gameplay.timings = type('Timing', (), {'measure': lambda self, key: nullcontext()})()
    frame = gameplay._capture()

    assert observed == [None]
    assert trace._current.get() is None
    assert frame.capture.backend == 'MSS' and frame.capture.reuse_mss
    assert not persistent.closed
