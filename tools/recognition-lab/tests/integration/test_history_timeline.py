"""Offscreen coverage of illustrative timing and live timeline isolation."""
import re

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from recognition_lab.app.main_window import MainWindow
from recognition_lab.inspection.history_preview import META
from recognition_lab.inspection.history_timing import RECORDS, TIMINGS, make_trace
from recognition_lab.diagnostics.performance_tree import trace_node
from tests.integration.test_timeline_panel import trace


def duration(text):
    match = re.search(r'(\d+(?:\.\d+)?) (ms|s)', text)
    assert match, text
    return float(match.group(1)) * (1000 if match.group(2) == 's' else 1)


def test_preview_offsets_outcomes_and_display_durations_are_consistent():
    assert 'S-001' not in TIMINGS
    for key, value in TIMINGS.items():
        assert value.record_id == key and value.start_ms <= value.end_ms
        assert value.duration_ms == duration(META[key].duration)
        assert value.duration_ms == duration(RECORDS[key].detail)
        assert value.outcome == META[key].outcome.lower()
        execution = TIMINGS[value.execution_id]
        assert execution.start_ms <= value.start_ms <= value.end_ms <= execution.end_ms
        if value.iteration_id:
            iteration = TIMINGS[value.iteration_id]
            assert iteration.start_ms <= value.start_ms <= value.end_ms <= iteration.end_ms
    assert TIMINGS['O-005'].end_ms > TIMINGS['O-006'].start_ms
    assert TIMINGS['O-006'].end_ms > TIMINGS['O-007'].start_ms
    assert TIMINGS['O-008'].outcome == 'rejected'
    assert TIMINGS['O-009'].start_ms > TIMINGS['O-008'].end_ms
    assert TIMINGS['O-025'].outcome == 'cancelled'
    for scope in ('E-003', 'E-005', 'I-003'):
        adapted, ids = make_trace(scope)
        assert adapted.root.duration_ms == TIMINGS[scope].duration_ms
        assert set(ids.values()) == {span.id for span in adapted.spans}
        assert all(span.parent_id is None or span.parent_id < span.id for span in adapted.spans)


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_history_timeline_scope_navigation_missing_and_live_restore(app, isolate_window_project_root):
    window = MainWindow()
    try:
        live = window.diagnostics_panel.timeline
        measured = trace('live', 'Run All')
        window.performance_panel.set_executions((trace_node(measured),), (measured,))
        window.performance_panel.select_trace_span('live', 2)
        live.canvas.zoom(2)
        live_view = live.canvas.time_range
        live_identity = live.selected_identity
        live_tree = window.performance_panel.tree.currentItem()
        diagnostics = window.diagnostics_panel
        diagnostics.setCurrentWidget(live)
        before = tuple(diagnostics.isTabEnabled(i) for i in range(diagnostics.count()))
        history, timeline = window.history_panel, window.history_timeline
        assert history.select_record('E-003')
        assert diagnostics.currentWidget() is timeline.panel
        assert timeline.scope.currentText() == 'Execution'
        assert timeline.panel.active_trace_id == 'preview:E-003'
        assert timeline.panel.selected_identity == ('preview:E-003', timeline.ids['E-003'])
        assert 'wall time 1200 ms' in timeline.summary.text()
        history.select_record('I-001')
        assert timeline.scope.currentText() == 'Iteration'
        assert timeline.panel.active_trace_id == 'preview:I-001'
        history.select_record('O-008')
        assert timeline.panel.selected_identity == ('preview:I-001', timeline.ids['O-008'])
        assert 'rejected' in timeline.summary.text() and 'Selected duration 40 ms' in timeline.summary.text()
        timeline.scope.setCurrentText('Execution')
        assert timeline.panel.active_trace_id == 'preview:E-003'
        assert timeline.panel.selected_identity[1] == timeline.ids['O-008']
        timeline.panel.canvas.span_clicked.emit(timeline.ids['O-009'])
        assert history.tree.currentItem() is history.items['O-009']
        assert window.history_viewer.record.id == 'O-009'
        assert window.history_inspector.properties.topLevelItem(0).text(1) == 'O-009'
        assert timeline.panel.selected_identity[1] == timeline.ids['O-009']
        history.select_record('S-001')
        assert timeline.panel.active_trace_id is None
        assert 'unavailable' in timeline.summary.text()
        history.live_button.click()
        assert diagnostics.currentWidget() is live
        assert tuple(diagnostics.isTabEnabled(i) for i in range(diagnostics.count())) == before
        assert live.canvas.time_range == live_view and live.selected_identity == live_identity
        assert window.performance_panel.tree.currentItem() is live_tree
    finally:
        window.close(); app.processEvents()


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_preview_canvas_click_and_outcome_colors(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.history_panel.select_record('I-001')
        timeline = window.history_timeline
        panel = timeline.panel
        window.show()
        window.resizeDocks([window.diagnostics_dock], [360], Qt.Orientation.Vertical)
        app.processEvents()
        canvas = panel.canvas
        target = timeline.ids['O-008']
        row, event = next((i, e) for i, lane in enumerate(canvas.visible_lanes)
                          for e in lane.events if e.span.id == target)
        canvas.verticalScrollBar().setValue(max(0, row * canvas.ROW - canvas.ROW))
        point = QPoint(round(canvas._x((event.start_ms + event.end_ms) / 2)),
                       canvas.HEADER + row * canvas.ROW - canvas.verticalScrollBar().value() + canvas.ROW // 2)
        assert canvas.viewport().rect().contains(point)
        QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)
        assert window.history_viewer.record.id == 'O-008'
        assert canvas.selected_span_id == target
        assert canvas._color(event).name() == '#d17a18'
        history = window.history_panel
        history.select_record('E-004')
        assert canvas._color(next(e for lane in canvas.lanes for e in lane.events if e.span.id == timeline.ids['E-004'])).name() == '#b54d4d'
        history.select_record('O-025')
        assert canvas._color(next(e for lane in canvas.lanes for e in lane.events if e.span.id == timeline.ids['O-025'])).name() == '#9354aa'
    finally:
        window.close(); app.processEvents()


def test_recorded_projection_preserves_nested_overlap_and_source_identity():
    from recognition_lab.execution import ExecutionStore, Lifecycle, OccurrenceTiming
    from recognition_lab.inspection.history_timeline import _presentation

    ticks = iter(range(0, 1_000_000, 1000))
    store = ExecutionStore(monotonic_clock=lambda: next(ticks))
    session = store.create_session()
    context = store.create_input_context(session.id, source_type='fixture', source_description='fixture')
    execution = store.create_execution(context.id, 'Recognition')
    store.transition(execution.id, Lifecycle.RUNNING)
    parent = store.create_operation(execution.id, 'Parent')
    store.transition(parent.id, Lifecycle.RUNNING)
    child = store.create_operation(execution.id, 'Child', parent_operation_id=parent.id)
    sibling = store.create_operation(execution.id, 'Overlapping sibling')
    independent = store.create_operation(execution.id, 'Different clock')
    for operation, domain, span_id, parent_id, end in (
        (child, 'worker', 2, 1, 300),
        (sibling, 'worker', 3, None, 500),
        (independent, 'other', 1, None, 400),
        (parent, 'worker', 1, None, 400),
    ):
        if operation is not parent:
            store.transition(operation.id, Lifecycle.RUNNING)
        store.record_operation_occurrence(
            operation.id, OccurrenceTiming(domain, 100, end, 'trace', span_id, parent_id))
        store.transition(operation.id, Lifecycle.COMPLETED)
    store.transition(execution.id, Lifecycle.FAILED)

    records = (store.get(execution.id), *store.children(execution.id))
    (root,), (_, worker, other), associations, preferred, _ = _presentation(records, (), ())
    assert root.status == 'failed'
    assert root.children[0].children[0].key == child.id
    spans = {span.id: span for span in worker.spans}
    assert spans[2].parent_id == 1 and spans[3].parent_id == worker.root.id
    assert spans[2].start_ns == spans[3].start_ns
    assert worker.id != other.id and other.spans[1].id == spans[1].id
    assert associations[preferred[parent.id]] == parent.id
    assert associations[preferred[independent.id]] == independent.id
    assert (worker.id, worker.root.id) not in associations
    grouping = next(node for node in root.children if node.measurement == 'Grouping by source trace')
    assert grouping.duration_ms is None and grouping.children[0].share(grouping) is None
