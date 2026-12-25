import numpy as np
"""Offscreen painting and synchronized performance selection."""
from PIL import Image
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QColor, QNativeGestureEvent, QPalette, QPointingDevice
from PySide6.QtWidgets import QApplication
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


def test_navigation_events_and_overview(app):
    from PySide6.QtGui import QWheelEvent

    panel = TimelinePanel()
    try:
        panel.set_traces((trace('run', 'Run'),))
        panel.resize(800, 210)
        panel.show()
        app.processEvents()
        canvas = panel.canvas
        plot = canvas.viewport()
        point = QPointF(canvas._x(25), 10)
        gesture = QNativeGestureEvent(Qt.NativeGestureType.ZoomNativeGesture,
                                      QPointingDevice.primaryPointingDevice(), 2,
                                      point, point, point, .5, QPointF())
        app.sendEvent(plot, gesture)
        assert canvas.time_range.zoom_factor == pytest.approx(1.5)
        assert canvas._x(25) == pytest.approx(point.x())

        def wheel(pixel, angle, modifier=Qt.KeyboardModifier.NoModifier):
            app.sendEvent(plot, QWheelEvent(point, point, pixel, angle, Qt.MouseButton.NoButton,
                                            modifier, Qt.ScrollPhase.ScrollUpdate, False))

        before = canvas.time_range
        wheel(QPoint(-2, -3), QPoint())
        assert canvas.time_range.start_ms > before.start_ms
        assert canvas.verticalScrollBar().value() == 3
        wheel(QPoint(), QPoint(0, 120), Qt.KeyboardModifier.ControlModifier)
        assert canvas.time_range.zoom_factor == pytest.approx(1.875)
        panel.select_span('run', 2)
        panel.fit_selected.click()
        assert canvas.time_range.width_ms == 48
        overview = panel.overview
        left, right = overview._window()
        assert left == pytest.approx(overview._x(16))
        assert right == pytest.approx(overview._x(64))
        button = Qt.MouseButton.LeftButton

        def drag(widget, start, dx):
            QTest.mousePress(widget, button, pos=start)
            QTest.mouseMove(widget, start + QPoint(dx, 0))
            QTest.mouseRelease(widget, button, pos=start + QPoint(dx, 0))

        drag(overview, QPoint(round((left + right) / 2), 20), 20)
        assert canvas.time_range.width_ms == 48
        assert canvas.time_range.start_ms > 16
        end = canvas.time_range.end_ms
        drag(overview, QPoint(round(overview._window()[0]), 20), 10)
        assert canvas.time_range.end_ms == pytest.approx(end)
        view = canvas.time_range
        panel.overview_toggle.click()
        panel.overview_toggle.click()
        assert canvas.time_range == view
        drag(plot, QPoint(round(canvas._x(40)), 10), -20)
        assert canvas.time_range.start_ms > view.start_ms
        assert panel.selected_identity == ('run', 2)
        panel.fit_button.click()
        canvas.verticalScrollBar().setValue(0)
        QTest.mouseDClick(plot, button, pos=QPoint(round(canvas._x(40)), canvas.HEADER + 2 * canvas.ROW + 5))
        assert canvas.time_range.width_ms == 48
    finally:
        delete_widget(panel)



def test_ruler_absolute_units_and_narrow_overview(app):
    from recognition_lab.diagnostics.timeline_layout import TimelineRange, ruler_marks

    panel = TimelinePanel()
    try:
        panel.set_traces((trace('run', 'Run'),))
        panel.canvas.zoom(100000)
        panel.overview.resize(80, 60)
        left, right = panel.overview._window()
        assert right - left < 1
        assert panel.overview._part((left + right) / 2) == 'body'
        for duration, unit in ((5000, 's'), (100, 'ms'), (.1, 'µs')):
            marks = ruler_marks(TimelineRange.fit(duration), 600, panel.fontMetrics())
            assert any(label.endswith(unit) for _, label in marks)
        marks = ruler_marks(panel.canvas.time_range, 600, panel.fontMetrics())
        assert any(label.startswith('50000') for _, label in marks)
    finally:
        delete_widget(panel)


@pytest.fixture
def navigation_panel(app):
    panel = TimelinePanel()
    panel.set_traces((trace('run', 'Run'),))
    panel.resize(800, 240)
    panel.show()
    app.processEvents()
    yield panel
    delete_widget(panel)


def test_native_pinch_boundaries_and_repeated_anchor(app, navigation_panel):
    canvas = navigation_panel.canvas
    canvas.zoom(4)
    point = QPointF(canvas._x(47), 10)
    kinds = Qt.NativeGestureType

    def send(kind, value=0.):
        event = QNativeGestureEvent(kind, QPointingDevice.primaryPointingDevice(), 2,
                                    point, point, point, value, QPointF())
        assert app.sendEvent(canvas.viewport(), event)
        assert event.isAccepted()

    initial = canvas.time_range
    send(kinds.BeginNativeGesture)
    assert canvas.time_range == initial
    for _ in range(40):
        send(kinds.ZoomNativeGesture, -.01)
        assert canvas._x(47) == pytest.approx(point.x(), abs=1e-9)
    assert canvas.time_range.zoom_factor == pytest.approx(4 * .99 ** 40)
    final = canvas.time_range
    send(kinds.EndNativeGesture)
    assert canvas.time_range == final


def test_canvas_drag_threshold_and_interruption(app, navigation_panel):
    panel = navigation_panel
    canvas = panel.canvas
    panel.select_span('run', 2)
    canvas.zoom(2)
    initial = canvas.time_range
    plot = canvas.viewport()
    start = QPoint(round(canvas._x(50)), 10)
    QTest.mousePress(plot, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(plot, start - QPoint(QApplication.startDragDistance() - 1, 0))
    assert canvas.time_range == initial
    QTest.mouseMove(plot, start - QPoint(QApplication.startDragDistance() + 1, 0))
    assert canvas.time_range.start_ms > initial.start_ms
    assert panel.selected_identity == ('run', 2)
    app.sendEvent(plot, QEvent(QEvent.Type.UngrabMouse))
    assert canvas._drag is None and not plot.testAttribute(Qt.WidgetAttribute.WA_SetCursor)
    QTest.mouseRelease(plot, Qt.MouseButton.LeftButton, pos=start)


def test_overview_recenter_clamp_and_right_edge(navigation_panel):
    panel = navigation_panel
    overview = panel.overview
    canvas = panel.canvas
    canvas.zoom(4)
    button = Qt.MouseButton.LeftButton
    QTest.mouseClick(overview, button, pos=QPoint(round(overview._x(75)), 20))
    assert canvas.time_range.time_at(.5) == pytest.approx(75, abs=.1)
    assert canvas.time_range.width_ms == 25
    QTest.mouseClick(overview, button, pos=QPoint(0, 20))
    assert canvas.time_range.start_ms == 0
    right = QPoint(round(overview._window()[1]), 20)
    QTest.mousePress(overview, button, pos=right)
    QTest.mouseMove(overview, right + QPoint(30, 0))
    assert canvas.time_range.start_ms == 0
    assert canvas.time_range.width_ms > 25
    QTest.mouseMove(overview, QPoint(overview.width() + 20, 20))
    assert canvas.time_range.end_ms == 100
    QTest.mouseRelease(overview, button, pos=right)
    assert overview._drag is None


def test_subpixel_overview_grips_and_body(navigation_panel):
    canvas = navigation_panel.canvas
    overview = navigation_panel.overview
    canvas.zoom(1e6)
    view = canvas.time_range
    left, right = overview._handles()
    assert overview._part(left) == 'left'
    assert overview._part(right) == 'right'
    assert view.width_ms == view.minimum_ms
    start = QPoint(round(overview._x(50)), 20)
    QTest.mousePress(overview, Qt.MouseButton.LeftButton, pos=start)
    QTest.mouseMove(overview, start + QPoint(10, 0))
    QTest.mouseRelease(overview, Qt.MouseButton.LeftButton, pos=start)
    assert canvas.time_range.start_ms > view.start_ms
    assert canvas.time_range.width_ms == view.width_ms
    for boundary, part in ((0, 'left'), (100, 'right')):
        canvas._set_range(view.pan_to(boundary))
        grip = overview._handles()[0 if part == 'left' else 1]
        assert 0 <= grip < overview.width()
        assert overview._part(grip) == part


def test_overview_cache_inputs(navigation_panel, monkeypatch):
    panel = navigation_panel
    overview = panel.overview
    overview.grab()
    original = overview._cache[1]
    panel.canvas.zoom(2)
    panel.canvas.horizontalScrollBar().setValue(0)
    overview.grab()
    assert overview._cache[1] is original

    def rebuilt():
        previous = overview._cache[1]
        overview.grab()
        assert overview._cache[1] is not previous

    palette = overview.palette()
    palette.setColor(QPalette.ColorRole.Base, QColor('red'))
    overview.setPalette(palette)
    rebuilt()
    font = overview.font()
    font.setBold(not font.bold())
    overview.setFont(font)
    rebuilt()
    overview.resize(overview.width() - 10, overview.height())
    rebuilt()
    panel.canvas.set_max_depth(0)
    rebuilt()
    monkeypatch.setattr(overview, 'devicePixelRatioF', lambda: 2.)
    rebuilt()
    image = overview._cache[1]
    assert image.devicePixelRatio() == 2
    assert image.width() == 2 * overview.width()
    assert image.height() == 2 * overview.height()


def test_overview_drag_cancellation_and_empty_execution(navigation_panel):
    panel = navigation_panel
    overview = panel.overview
    point = QPoint(overview.width() // 2, 20)
    for interrupt in (lambda: panel.overview_toggle.click(),
                      lambda: panel.set_traces((trace('other', 'Other'),)),
                      lambda: panel.set_traces(())):
        QTest.mousePress(overview, Qt.MouseButton.LeftButton, pos=point)
        assert overview._drag is not None
        interrupt()
        assert overview._drag is None
        assert not overview.testAttribute(Qt.WidgetAttribute.WA_SetCursor)
        QTest.mouseRelease(overview, Qt.MouseButton.LeftButton, pos=point)
        if overview.isHidden():
            panel.overview_toggle.click()
    assert overview._cache is None
    overview.resize(12, 60)
    overview.grab()
    assert overview._cache is None
    panel.set_traces((trace('new', 'New'),))
    overview.grab()
    assert overview._cache is not None
    panel.canvas.zoom(1e6)
    left, right = overview._handles()
    assert 0 <= left < right < overview.width()
    assert [overview._part(x) for x in (left, (left + right) / 2, right)] == ['left', 'body', 'right']


def test_dense_overview_preserves_measured_gaps(navigation_panel):
    panel = navigation_panel
    root = trace('dense', 'Dense').root
    spans = tuple(TraceSpan(i, 0, 'Work', root.start_ns + 10_000_000,
                            root.start_ns + 20_000_000, i, 'worker', 'completed')
                  for i in range(1, 81))
    panel.set_traces((ExecutionTrace('dense', (root, *spans)),))
    overview = panel.overview
    overview.grab()
    image = overview._cache[1].toImage()
    ratio = image.devicePixelRatio()
    activity = overview.palette().text().color()
    background = overview.palette().base().color()
    for row in range(2, 40):
        y = int(row * ratio)
        assert image.pixelColor(int(overview._x(15) * ratio), y) == activity
        if row > 2:
            assert image.pixelColor(int(overview._x(50) * ratio), y) == background
    assert image.pixelColor(int(overview._x(15) * ratio), int(40 * ratio)) == background
