from contextvars import Context

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
from recognition_lab.recognition import trace
from tests.integration.test_capture_continuation import window
from tests.integration.test_live_performance import measurement, performance_visible
from tests.integration.test_timeline_panel import click_span


@pytest.mark.parametrize('region', [False, True])
def test_capture_execution_waits_and_restores(app, window, monkeypatch, region):
    window.show()
    window.configuration_dialog.show()
    window.hide_panel.setChecked(True)
    pending = []
    selection_ticks = (145, 1145) if region else ()
    wait_ticks = (1150, 1500, 1501, 1509) if region else (150, 500)
    offset = 1000 if region else 0
    ticks = iter((100, 110, 140, *selection_ticks, *wait_ticks,
                  *(tick + offset for tick in (510, 560, 570, 590, 600, 680, 690, 810, 820))))
    monkeypatch.setattr(trace, 'perf_counter_ns', lambda: next(ticks) * 1_000_000)
    monkeypatch.setattr(ui.QTimer, 'singleShot', lambda delay, callback: pending.append((delay, callback)))
    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'mock')
    recorder = window.history_recorder
    store = recorder.repository.store

    def capture(*args):
        assert window.capture_in_progress
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        return frame

    record_capture = recorder.record_capture

    def record(*args, **kwargs):
        assert window.session.frame.image is frame.image and not window.capture_in_progress
        assert window.isVisible() and window.configuration_dialog.isVisible()
        return record_capture(*args, **kwargs)

    monkeypatch.setattr(ui, 'capture_frame', capture)
    monkeypatch.setattr(recorder, 'record_capture', record)

    def select(*args):
        assert window.capture_in_progress
        assert not window.isVisible() and not window.configuration_dialog.isVisible()
        assert not pending
        return (0, 0, 32, 20)

    monkeypatch.setattr(ui, 'select_region', select)
    window.capture(region)
    assert recorder.current_context is None and window.capture_in_progress
    assert not window.isVisible() and not window.configuration_dialog.isVisible()
    (delay, finish), = pending
    assert delay == 250
    Context().run(finish)

    context = recorder.current_context
    execution, = store.children(context.id)
    name = 'Capture Region' if region else 'Capture Screen'
    assert execution.name == name and execution.status == Lifecycle.COMPLETED
    image, _ = store.initial_artifacts(context.id)
    event, = store.events(execution.id)
    assert event.event_type == 'image_acquired' and event.artifact_ids == (image.id,)

    root, *stages = store.children(execution.id)
    assert root.name == name and root.parent_operation_id is None
    assert [stage.name for stage in stages] == [
        'Prepare capture', *(['Select region'] if region else []), 'Scheduled wait',
        *(['Validate capture monitor'] if region else []), 'Acquire screen', 'Prepare image',
        'Publish image', 'Restore application',
    ]
    assert all(stage.parent_operation_id == root.id for stage in stages)
    assert all(op.status == Lifecycle.COMPLETED for op in (root, *stages))
    spans = [op.occurrence.occurrence for op in (root, *stages)]
    expected = [(100, 820 + offset), (110, 140)]
    if region:
        expected.extend([(145, 1145), (1150, 1500), (1501, 1509)])
    else:
        expected.append((150, 500))
    expected.extend((start + offset, end + offset)
                    for start, end in [(510, 560), (570, 590), (600, 680), (690, 810)])
    assert [(span.start_ns // 1_000_000, span.end_ns // 1_000_000) for span in spans] == expected

    panel = window.performance_panel
    timeline = window.diagnostics_panel.timeline
    retained, = panel._traces
    assert [(span.trace_id, span.span_id, span.parent_span_id, span.start_ns, span.end_ns)
            for span in spans] == [(retained.id, span.id, span.parent_id, span.start_ns, span.end_ns)
                                   for span in retained.spans]
    assert [node.label for node in panel._roots[0].children] == [stage.name for stage in stages]
    assert performance_visible(window)
    tabs = window.inspector_pages
    assert tabs.currentWidget() is window.inspector_controller.image_inspector
    bar = tabs.tabBar()
    QTest.mouseClick(bar, Qt.MouseButton.LeftButton, pos=bar.tabRect(tabs.indexOf(panel.inspector)).center())
    window.refresh_performance()
    assert tabs.currentWidget() is panel.inspector
    assert measurement(window, 'Measurement') == 'Total elapsed time (host wall clock)'
    assert measurement(window, 'Wall time') == ('1,720.000 ms' if region else '720.000 ms')
    assert measurement(window, 'Recorded scheduled waiting') == '350.000 ms'
    assert measurement(window, 'Elapsed excluding scheduled waiting') == ('1,370.000 ms' if region else '370.000 ms')
    if region:
        assert measurement(window, 'Recorded region selection') == '1,000.000 ms'
        assert measurement(window, 'Elapsed excluding region selection') == '720.000 ms'
        assert measurement(window, 'Elapsed excluding region selection and scheduled waiting') == '370.000 ms'

    window.configuration_dialog.hide()
    window.diagnostics_panel.setCurrentWidget(timeline)
    window.resizeDocks([window.diagnostics_dock], [350], Qt.Orientation.Vertical)
    app.processEvents()
    waiting_span = next(span for span in retained.spans if span.name == 'Scheduled wait')
    explorer = window.explorer_tabs.currentWidget()
    click_span(timeline.canvas, waiting_span.id)
    assert window.explorer_tabs.currentWidget() is explorer
    assert panel.tree.currentItem().text(0) == 'Scheduled wait'
    assert measurement(window, 'Wall time') == '350.000 ms'
    assert timeline.selected_identity == (retained.id, waiting_span.id)
    panel.tree.setCurrentItem(panel.tree.topLevelItem(0))
    assert timeline.selected_identity == (retained.id, retained.root.id)
    assert measurement(window, 'Execution ID') == execution.readable_id
    window.explorer_tabs.setCurrentWidget(window.recognition_explorer)
    assert tabs.currentWidget() is panel.inspector

    workspace = window.workspace.currentWidget()
    live_key, live_span = panel.selected_key, timeline.selected_identity
    window.history_panel.select_record(execution.id)
    assert window.history_viewer.record == execution
    assert tabs.currentWidget() is window.history_inspector
    assert performance_visible(window) and panel.historical
    assert window.session.frame.image is frame.image
    assert panel._traces and retained not in panel._traces
    assert timeline.selected_identity == window.history_timeline.preferred[execution.id]
    window.select_inspector_page('performance')
    assert tabs.currentWidget() is panel.inspector
    assert measurement(window, 'Measurement') == 'Execution lifecycle'
    assert measurement(window, 'Execution ID') == execution.readable_id
    assert panel._roots[0].session_execution_id == execution.readable_id
    assert timeline.jobs.count() > 1
    for index in range(timeline.jobs.count()):
        assert timeline.jobs.itemText(index).split(' · ').count(execution.readable_id) == 1

    window.history_panel.return_to_live()
    assert window.workspace.currentWidget() is workspace
    assert window.session.frame.image is frame.image
    assert not panel.historical and panel._traces == (retained,)
    assert panel.selected_key == live_key and timeline.selected_identity == live_span
    assert window.diagnostics_panel.currentWidget() is timeline
    assert tabs.currentWidget() is panel.inspector
    assert measurement(window, 'Execution ID') == execution.readable_id
    assert panel.inspector.title.text() == panel.tree.currentItem().text(0)


@pytest.mark.parametrize(('region', 'failure'), [
    (region, failure)
    for region in (False, True)
    for failure in ('no_monitor', 'timer', 'backend', 'publication', 'restoration')
] + [(True, 'cancel'), (True, 'selection')])
def test_unsuccessful_capture_restores_and_discards_timing(window, monkeypatch, region, failure):
    window.show()
    window.configuration_dialog.show()
    window.overlay.show()
    window.hide_panel.setChecked(True)
    warnings, pending, traces = [], [], []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args))

    def fail(*args):
        raise RuntimeError(failure)

    def recorder():
        value = trace.TraceRecorder()
        traces.append(value)
        return value

    def select(*args):
        if failure == 'selection':
            fail()
        return None if failure == 'cancel' else (0, 0, 32, 20)

    monkeypatch.setattr(ui, 'select_region', select)

    def schedule(delay, callback):
        pending.append(callback)
        if failure == 'timer':
            fail()

    monkeypatch.setattr(ui, 'TraceRecorder', recorder)
    monkeypatch.setattr(ui.QTimer, 'singleShot', schedule)
    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'mock')
    monkeypatch.setattr(ui, 'capture_frame', fail if failure == 'backend' else lambda *args: frame)
    if failure == 'no_monitor':
        monkeypatch.setattr(window.monitor, 'currentData', lambda: None)
    if failure == 'publication':
        monkeypatch.setattr(window, '_accept_acquired_frame', fail)
    if failure == 'restoration':
        update = window.update_action_states

        def update_then_fail():
            update()
            if not window.capture_in_progress and window.session.frame.image is frame.image and not warnings:
                fail()

        monkeypatch.setattr(window, 'update_action_states', update_then_fail)

    history = window.history_recorder
    old_frame = window.session.frame
    context = history.record_capture(old_frame, region=False)
    store = history.repository.store

    window.capture(region)
    if pending:
        pending.pop()()

    assert len(warnings) == int(failure != 'cancel')
    assert not window.capture_in_progress
    assert window.isVisible() and window.configuration_dialog.isVisible()
    if failure == 'restoration':
        assert window.session.frame.image is frame.image and history.current_context is None
    else:
        assert window.overlay.isVisible()
        assert window.session.frame is old_frame and history.current_context == context
    assert store.children(history.repository.session.id) == (context,)
    assert store.children(context.id) == ()
    assert window.performance_panel._roots == ()
    if failure == 'no_monitor':
        assert traces == []
    else:
        recorded, = traces
        spans = recorded.snapshot().spans
        assert spans[-1].name == 'Restore application'
        if failure in ('cancel', 'selection'):
            assert [span.name for span in spans[1:]] == [
                'Prepare capture', 'Select region', 'Restore application',
            ]
            assert not pending


@pytest.mark.parametrize('capture_failed', [False, True])
def test_window_restoration_failure_still_restores_other_surfaces(window, monkeypatch, capture_failed):
    window.show()
    window.configuration_dialog.show()
    window.overlay.show()
    window.hide_panel.setChecked(True)
    warnings = []
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: warnings.append(args[2]))

    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'mock')
    capture_error = RuntimeError('screen backend failed')
    window_error = RuntimeError('main window could not be shown')
    update_error = RuntimeError('action states could not be refreshed')
    attempts = []

    def capture(*args):
        if capture_failed:
            raise capture_error
        return frame

    def show_main():
        attempts.append('main')
        raise window_error

    show_configuration = window.configuration_dialog.show

    def show_dialog():
        attempts.append('configuration')
        show_configuration()

    show_overlay = window.overlay.show

    def restore_overlay():
        attempts.append('overlay')
        show_overlay()

    update_actions = window.update_action_states

    def update_then_fail():
        update_actions()
        if attempts and not warnings:
            assert not window.capture_in_progress
            attempts.append('actions')
            raise update_error

    monkeypatch.setattr(ui, 'capture_frame', capture)
    monkeypatch.setattr(window, 'show', show_main)
    monkeypatch.setattr(window.configuration_dialog, 'show', show_dialog)
    monkeypatch.setattr(window.overlay, 'show', restore_overlay)
    monkeypatch.setattr(window, 'update_action_states', update_then_fail)

    window.capture(False)

    primary = capture_error if capture_failed else window_error
    expected_attempts = ['main', 'configuration']
    if capture_failed:
        expected_attempts.append('overlay')
    assert attempts == [*expected_attempts, 'actions']
    assert not window.capture_in_progress
    assert warnings[0].splitlines()[0] == str(primary)
    secondary = [window_error, update_error] if capture_failed else [update_error]
    for exc in secondary:
        detail = f'Application restoration failed: RuntimeError: {exc}'
        assert detail in primary.__notes__
        assert detail in window.session_log.text()
    history = window.history_recorder
    assert history.repository.store.children(history.repository.session.id) == ()
