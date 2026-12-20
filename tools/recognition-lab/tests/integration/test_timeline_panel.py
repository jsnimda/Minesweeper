import numpy as np
"""Offscreen painting and synchronized performance selection."""
from PIL import Image
import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.diagnostics.performance_panel import PerformancePanel
from recognition_lab.diagnostics.performance_tree import PerformanceNode, trace_node
from recognition_lab.diagnostics.timeline_panel import TimelinePanel
from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan
from tests.integration.test_performance_panel import find
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.qt import delete_widget


def trace(identity, root_name, origin=1_000_000_000):
    def span(ident, parent, name, start, end, thread=10, inputs=None, passes=None):
        return TraceSpan(ident, parent, name, origin + start * 1_000_000, origin + end * 1_000_000,
                         thread, 'worker', 'completed', inputs=inputs, passes=passes, device='cpu')
    return ExecutionTrace(identity, (
        span(0, None, root_name, 0, 100),
        span(1, 0, 'Geometry stage', 10, 80),
        span(2, 1, 'Geometry model forward (host call)', 20, 60, inputs=5, passes=1),
        span(3, 0, 'Numeric stage', 30, 45, thread=11),
    ))


def click_span(canvas, span_id):
    row, event = next((i, event) for i, lane in enumerate(canvas.visible_lanes)
                      for event in lane.events if event.span.id == span_id)
    point = QPoint(round(canvas._x((event.start_ms + event.end_ms) / 2)),
                   canvas.HEADER + row * canvas.ROW - canvas.verticalScrollBar().value() + canvas.ROW // 2)
    assert canvas.viewport().rect().contains(point)
    QTest.mouseClick(canvas.viewport(), Qt.MouseButton.LeftButton, pos=point)


def test_timeline_jobs_zoom_filter_paint_and_tree_selection(app):
    panel = PerformancePanel()
    timeline = TimelinePanel()
    try:
        panel.bind_timeline(timeline)
        assert timeline.jobs.currentText() == 'No recorded jobs' and not timeline.jobs.isEnabled()
        old, new = trace('older', 'Detection API'), trace('newer', 'Run All', 2_000_000_000)
        roots = trace_node(old), trace_node(new), PerformanceNode('unmeasured', 'Failed attempt', '')
        # Give independent standalone trace roots distinct keys.
        from dataclasses import replace
        roots = (replace(roots[0], key=old.id), replace(roots[1], key=new.id), roots[2])
        panel.set_executions(roots, (old, new))
        timeline.resize(850, 260); timeline.show(); app.processEvents()
        assert timeline.jobs.count() == 2 and timeline.active_trace_id == new.id
        assert timeline.canvas.time_range.start_ms == 0 and timeline.canvas.time_range.end_ms == 100
        assert len(timeline.canvas.lanes) == 4
        # Click a real painted span, including a span on another host thread.
        click_span(timeline.canvas, 3)
        assert panel.inspector.title.text() == 'Numeric stage'
        assert timeline.selected_identity == (new.id, 3)
        assert panel.tree.currentItem().parent().isExpanded()
        assert panel.tree.currentItem().text(0).startswith('Numeric stage')
        # Job selection resolves the root, not a coincident ID in another trace.
        timeline.jobs.setCurrentIndex(0)
        assert timeline.active_trace_id == old.id and timeline.selected_identity == (old.id, 0)
        assert panel.inspector.title.text() == 'Detection API'
        assert timeline.canvas.time_range.start_ms == 0
        panel.select_trace_span(new.id, 2)
        assert timeline.active_trace_id == new.id and timeline.selected_identity == (new.id, 2)
        assert panel.inspector.title.text() == 'Geometry model forward (host call)'
        # Zoom/pan the actual view and preserve it during identical context refresh.
        timeline.zoom_in.click(); timeline.zoom_in.click(); app.processEvents()
        assert timeline.canvas.time_range.zoom_factor > 1
        bar = timeline.canvas.horizontalScrollBar()
        assert bar.maximum() > 0 and bar.isVisible()
        bar.setValue(bar.maximum())
        assert timeline.canvas.time_range.end_ms == pytest.approx(100, abs=.0001)
        view = timeline.canvas.time_range
        panel.set_executions(roots, (old, new))
        assert timeline.canvas.time_range == view and timeline.selected_identity == (new.id, 2)
        timeline.fit_button.click(); app.processEvents()
        assert timeline.canvas.time_range.zoom_factor == 1
        # Filter rows, then reveal a deep span through tree selection.
        timeline.levels.setCurrentIndex(1)
        assert all(lane.depth == 0 for lane in timeline.canvas.visible_lanes)
        panel.select_trace_span(new.id, 2)
        assert timeline.levels.currentIndex() == 0 and timeline.selected_identity == (new.id, 2)
        app.processEvents()
        canvas = timeline.canvas
        row, event = next((i, event) for i, lane in enumerate(canvas.visible_lanes)
                          for event in lane.events if event.span.id == 1)
        y = canvas.HEADER + row * canvas.ROW - canvas.verticalScrollBar().value() + 4
        x = round(canvas._x(15))
        image = canvas.viewport().grab().toImage()
        assert image.pixelColor(x, y).getRgb()[:3] == canvas._color(event).getRgb()[:3]
        # Selecting an untimestamped grouping is not a fabricated timeline event.
        panel.tree.setCurrentItem(find(panel.tree, 'Failed attempt'))
        assert timeline.selected_identity is None and timeline.active_trace_id == new.id
        panel.set_executions(roots[:1], (old,))
        assert timeline.active_trace_id == old.id and timeline.jobs.count() == 1
        panel.set_executions((), ())
        assert timeline.active_trace_id is None and timeline.selected_identity is None
        assert not timeline.jobs.isEnabled() and not timeline.zoom_in.isEnabled()
    finally:
        delete_widget(timeline)
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


def test_timeline_in_dock_selects_performance_without_touching_recognition(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'test'))
        prediction = board()
        result = grids_result(prediction)
        result.execution_trace = trace('run', 'Run All')
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
        window.pipeline.phase, window.pipeline.phase_id = object(), 2
        window.pipeline.cell, window.pipeline.cell_id = object(), 3
        window.recognition_controller.accept_result(result, selected_grid=result.grids[0])
        state = window.session.selection
        from recognition_lab.recognition.results import CompleteRecognition
        window.live_performance.started(1, 'all recognition', window.session.generation)
        window.record_recognition_result(1, 'all', CompleteRecognition(result, 'no_model'))
        publish(state, recognition(window.session.frame.image, result, result.grids[0], prediction))
        state.select_cell(0, 0); window.refresh_selection()
        selected, cell = state.selected, state.selected_cell
        previous = window.inspector_controller.cell_inspector
        window.inspector_pages.setCurrentWidget(previous)
        timeline = window.diagnostics_panel.timeline
        window.diagnostics_panel.setCurrentWidget(timeline)
        window.show()
        window.resizeDocks([window.diagnostics_dock], [300], Qt.Orientation.Vertical)
        app.processEvents()
        window.inspection_tabs.setCurrentWidget(window.solver_panel)
        click_span(timeline.canvas, 2)
        assert window.explorer_tabs.currentWidget() is window.recognition_explorer
        assert window.inspection_tabs.currentWidget() is window.solver_panel
        assert window.inspector_pages.currentWidget() is window.performance_panel.inspector
        assert timeline.selected_identity == ('run', 2)
        assert (state.selected, state.selected_cell) == (selected, cell)
        window.explorer_tabs.setCurrentWidget(window.performance_panel.explorer)
        assert window.inspector_pages.currentWidget() is window.performance_panel.inspector
        assert (state.selected, state.selected_cell) == (selected, cell)
        window.set_frame(Frame(np.array(Image.new('RGB', (20, 20))), None, 'new'))
        assert timeline.active_trace_id is None and timeline.selected_identity is None
    finally:
        window.close(); app.processEvents()
