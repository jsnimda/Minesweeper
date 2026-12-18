import pytest
"""Boundary, reference and timeline regressions for historical preview."""
import numpy as np
import skia
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette

from recognition_lab.app.main_window import MainWindow
from recognition_lab.diagnostics.timeline_layout import layout_trace
from recognition_lab.inspection.history_preview import CAPTURES, capture_boundaries
from recognition_lab.inspection.history_timing import TIMINGS, make_trace
from recognition_lab.viewer.viewport import ViewportTransform


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_boundaries_do_not_change_pixels_or_cursor_and_use_image_coordinates(app, isolate_window_project_root):
    window = MainWindow()
    try:
        panel, view, canvas = window.history_panel, window.history_viewer, window.canvas
        panel.select_record('O-011')
        capture = CAPTURES['O-009']
        for mode in ('Raw capture', 'Observed composite', 'Accepted composite', 'Capture focus', 'Capture provenance', 'Recognized board'):
            view.mode.setCurrentText(mode)
            window.history_boundaries.setChecked(False)
            canvas.set_transform(ViewportTransform(2, 17, 23))
            before = np.asarray(canvas.source_image).copy()
            inspection = canvas.inspect_at(37, 43)
            window.history_boundaries.setChecked(True)
            assert np.array_equal(np.asarray(canvas.source_image), before)
            assert canvas.inspect_at(37, 43) == inspection
            assert canvas.transform == ViewportTransform(2, 17, 23)
            assert canvas.visualization is not None
            regions = capture_boundaries(capture, mode, 'O-011')
            if mode == 'Raw capture':
                assert regions == (((0, 0, capture.rect[2], capture.rect[3]), True),)
            elif mode == 'Accepted composite':
                assert regions == ((capture.rect, True),)
            else:
                assert len(regions) == 2 and regions[-1] == (capture.rect, True)
            # Canvas applies image transform; the callback must draw boundaries in image space.
            surface = skia.Surface(300, 220)
            skcanvas = surface.getCanvas()
            skcanvas.clear(skia.ColorTRANSPARENT)
            skcanvas.translate(17, 23); skcanvas.scale(2, 2)
            canvas.visualization(skcanvas, 2, 1)
            pixels = np.asarray(surface.makeImageSnapshot())
            x, y, _, _ = regions[-1][0]
            assert pixels[round(23 + 2*y), round(17 + 2*x), 3] > 0
        panel.select_record('O-012')
        view.mode.setCurrentText('Recognized board')
        view.overlay.setChecked(True)
        window.history_boundaries.setChecked(True)
        assert canvas.visualization is not None
        window.history_boundaries.setChecked(False)
        assert canvas.visualization is not None  # solver overlay remains active
    finally:
        window.close(); app.processEvents()


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_record_references_use_link_styling_and_navigate(app, isolate_window_project_root):
    window = MainWindow()
    try:
        panel, inspector = window.history_panel, window.history_inspector
        panel.select_record('O-008')
        tree = inspector.properties
        fields = {tree.topLevelItem(i).text(0): tree.topLevelItem(i) for i in range(tree.topLevelItemCount())}
        link = fields['Parent execution']
        assert link.text(1) == 'E-003' and link.font(1).underline()
        assert link.foreground(1).color() == tree.palette().color(QPalette.ColorRole.Link)
        assert 'Double-click' in link.toolTip(1)
        ordinary = fields['Outcome']
        assert not ordinary.font(1).underline() and ordinary.data(0, Qt.ItemDataRole.UserRole) is None
        child = fields['Outputs'].child(0)
        assert child.text(1) == 'O-009' and child.font(1).underline()
        assert 'Double-click' in child.toolTip(1)
        inspector._navigate(child, 1)
        assert window.history_viewer.record.id == 'O-009'
        panel.select_record('S-001')
        fields = {tree.topLevelItem(i).text(0): tree.topLevelItem(i) for i in range(tree.topLevelItemCount())}
        assert fields['Parent execution'].text(1) == 'Unavailable'
        assert not fields['Parent execution'].font(1).underline()
        assert fields['Parent execution'].data(0, Qt.ItemDataRole.UserRole) is None
    finally:
        window.close(); app.processEvents()


def test_category_lanes_keep_independent_illustrative_threads():
    trace, ids = make_trace('E-003')
    spans = {key: next(s for s in trace.spans if s.id == ident) for key, ident in ids.items()}
    for key, span in spans.items():
        value = TIMINGS[key]
        assert (span.category, span.thread_id, span.thread_name) == (value.category, value.thread_id, value.thread_name)
    assert spans['O-005'].category != spans['O-008'].category
    assert spans['O-005'].thread_id == spans['O-008'].thread_id
    assert spans['O-005'].thread_id != spans['O-006'].thread_id
    assert spans['O-006'].thread_id != spans['O-007'].thread_id
    lanes = layout_trace(trace, group_by_category=True)
    assert all(lane.thread_id is None and lane.category for lane in lanes)
    assert all(event.span.category == lane.category for lane in lanes for event in lane.events)
    for execution in ('E-003', 'E-005'):
        operations = [t for t in TIMINGS.values() if t.execution_id == execution and t.category not in ('Execution', 'Iteration')]
        for i, left in enumerate(operations):
            for right in operations[i+1:]:
                if left.start_ms < right.end_ms and right.start_ms < left.end_ms:
                    assert left.thread_id != right.thread_id


@pytest.mark.skip(reason='Retired synthetic History UI; production uses recorded history')
def test_iteration_scope_availability_and_fallback(app, isolate_window_project_root):
    window = MainWindow()
    try:
        panel, timeline = window.history_panel, window.history_timeline
        iteration = timeline.scope.model().item(1)
        for identity in ('S-001', 'E-001', 'O-001', 'E-004', 'O-015'):
            panel.select_record(identity)
            assert not iteration.isEnabled() and timeline.scope.currentText() == 'Execution'
        panel.select_record('I-001')
        assert iteration.isEnabled() and timeline.scope.currentText() == 'Iteration'
        panel.select_record('O-008')
        assert iteration.isEnabled() and timeline.scope.currentText() == 'Iteration'
        panel.select_record('O-013')
        assert not iteration.isEnabled() and timeline.scope.currentText() == 'Execution'
        assert timeline.panel.active_trace_id == 'preview:E-004'
        timeline.scope.setCurrentIndex(1)
        assert timeline.scope.currentText() == 'Execution'
        panel.select_record('O-022')
        assert iteration.isEnabled()
        timeline.scope.setCurrentText('Iteration')
        assert timeline.panel.active_trace_id == 'preview:I-003'
        timeline.panel.canvas.span_clicked.emit(timeline.ids['O-025'])
        assert window.history_viewer.record.id == 'O-025'
        panel.return_to_live()
    finally:
        window.close(); app.processEvents()
