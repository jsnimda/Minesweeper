import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox
from recognition_lab.execution import Lifecycle
from tests.integration.test_capture_continuation import window
from tests.integration.test_gameplay_workflow import game, wait_for_gameplay
from tests.integration.test_recognition_history import prepare, recognition_executions
from tests.support.operations import deliver
from recognition_lab.recognition.results import RecognitionResult
from recognition_lab.viewer.viewport import ViewportTransform


def test_history_source_and_live_restoration_across_relayouts(app, window, tmp_path):
    toolbar = window.viewer_toolbar
    history = window.history_viewer
    actions = toolbar.actions()
    _, context = prepare(window, tmp_path)
    window.resize(1650, 900)
    window.show()
    app.processEvents()
    transform = ViewportTransform(2, 19, 27)
    window.canvas.set_transform(transform)
    live_image = window.canvas.source_image
    for _ in range(2):
        assert window.history_panel.select_record(context.id)
        assert history.active and toolbar.actions() == actions
        assert context.source_description in window.content_label.text()
        for width in (420, 1650):
            window.resize(width, 900)
            toolbar.layout().activate()
            app.processEvents()
        assert np.array_equal(np.asarray(window.canvas.source_image.convert('RGB')), window.session.frame.image)

        window.history_panel.return_to_live()
        assert not history.active and toolbar.actions() == actions
        app.processEvents()
        assert window.active_content_mode() == 'Source image'
        assert window.viewer_content.kind == 'source'
        assert window.canvas.source_image.tobytes() == live_image.tobytes()
        assert window.canvas.transform == transform


def test_empty_open_and_real_recognition_record(app, window, tmp_path):
    panel = window.history_panel
    assert not panel.items and panel.empty.text() == 'No recorded history.'
    window.explorer_tabs.setCurrentWidget(panel)
    assert not window.history_viewer.active
    recorder, context = prepare(window, tmp_path)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo')
    deliver(app, window.operations)
    execution, = recognition_executions(recorder.repository.store, context)
    assert execution.id in panel.items and context.id in panel.items
    assert panel.select_record(execution.id)
    assert np.array_equal(np.asarray(window.canvas.source_image.convert('RGB')), window.session.frame.image)
    transform = ViewportTransform(2, 17, 23)
    window.canvas.set_transform(transform)
    image = window.canvas.source_image
    window.annotation_opacity.setValue(0)
    window.annotation_overlap_opacity.setValue(0)
    assert window.canvas.transform == transform and window.canvas.source_image is image
    assert window.canvas.visualization is None
    assert not window.actions['analyze_board'].isEnabled()
    assert window.history_timeline.panel.canvas.trace is not None
    assert 'recording lifecycle' in window.history_timeline.summary.text()
    panel.return_to_live()
    assert not window.history_viewer.active


def test_solver_gameplay_images_and_restore(app, game):
    w = game.window
    recorder = w.history_recorder
    context = recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run(); deliver(app, w.operations)
    w.gameplay_controller.start()
    wait_for_gameplay(w)
    solver, gameplay = recorder.repository.store.children(context.id)
    panel = w.history_panel
    assert solver.id in panel.items and gameplay.id in panel.items
    frame, cell, result = w.session.frame, w.session.selection.cell_result, w.solver_controller.current_result
    transform, inspector, timeline = w.canvas.transform, w.inspector_pages.currentWidget(), w.diagnostics_panel.currentWidget()
    w.inspection_tabs.setCurrentWidget(w.layers_panel)
    w.layer_widgets['boundaries'].setChecked(False)
    w.solver_overlay.setChecked(False)
    w.show_overlays.setChecked(False)
    checks = [*w.visualization_state.widgets.values(), w.show_overlays, w.pixel_grid]
    visibility = [check.isChecked() for check in checks]
    assert panel.select_record(solver.id)
    assert w.inspection_tabs.currentWidget() is w.layers_panel
    tabs = w.inspector_pages
    assert tabs.currentWidget() is w.history_inspector
    assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == ['Properties', 'Performance', 'History']
    assert tabs.tabBar().isEnabled() and w.history_inspector.isEnabled()
    QTest.keyClick(w.history_inspector.properties, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
    assert w.canvas.source_image is not None
    assert w.history_viewer.prepared.grids[0].grid is cell.source_result.geometry_evidence.grids[0]
    assert 'safe' in w.solver_dashboard.fields['counts'].text(1)
    assert len(w.history_timeline.panel.canvas.trace.spans) == 1
    assert panel.select_record(gameplay.id)
    assert panel.select_record((gameplay.id, 'before'))
    before = next(link for link in gameplay.recognition_results if link.role == 'before')
    assert w.history_viewer._image_key[0] == before.source_id
    assert np.array_equal(np.asarray(w.canvas.source_image.convert('RGB')),
                          recorder.repository.payload(before.source_id))
    assert [check.isChecked() for check in checks] == visibility
    panel.return_to_live()
    assert [check.isChecked() for check in checks] == visibility
    assert w.session.frame is frame and w.session.selection.cell_result is cell
    assert w.solver_controller.current_result is result and w.canvas.transform == transform
    assert w.inspector_pages.currentWidget() is inspector and w.diagnostics_panel.currentWidget() is timeline
    assert w.inspection_tabs.currentWidget() is w.layers_panel
    assert tabs.tabBar().isEnabled()


def test_clear_confirmation_and_record_again(app, window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    window.pipeline.detect = lambda *args: RecognitionResult()
    window.recognition_controller.run('yolo'); deliver(app, window.operations)
    execution, = recognition_executions(recorder.repository.store, context)
    window.history_panel.select_record(execution.id)
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.No)
    window.history_panel.clear_button.click()
    assert recorder.current_context.id == context.id and window.history_viewer.active
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    window.history_panel.clear_button.click()
    assert not window.history_panel.items and not window.history_viewer.active
    assert window.history_panel.tree.currentItem() is window.history_panel.live_item
    assert not window.history_panel.clear_button.isEnabled()
    window.recognition_controller.run('yolo'); deliver(app, window.operations)
    current = recorder.current_context
    assert current.id != context.id
    assert recorder.repository.store.children(current.id)[0].status == Lifecycle.COMPLETED


def test_actual_tree_categories_and_operation_timing(app, window, tmp_path):
    from recognition_lab.diagnostics.performance_tree import trace_node
    from tests.integration.test_timeline_panel import trace

    recorder, context = prepare(window, tmp_path)
    live = trace("live-view", "Open Image")
    performance = window.performance_panel
    timeline = window.diagnostics_panel.timeline
    performance.set_executions((trace_node(live),), (live,))
    performance.select_trace_span(live.id, 2)
    timeline.canvas.zoom(2)
    live_view = timeline.view_state()
    live_key = performance.selected_key
    diagnostics = window.diagnostics_panel
    live_tab = diagnostics.currentWidget()
    assert sum(diagnostics.tabText(i) == "Timeline" for i in range(diagnostics.count())) == 1
    from recognition_lab.execution import ConfigurationSnapshot, OccurrenceTiming
    store = recorder.repository.store
    execution = store.create_execution(context.id, 'cell recognition', configuration=ConfigurationSnapshot({'device': 'cpu'}))
    store.transition(execution.id, Lifecycle.RUNNING)
    iteration = store.create_iteration(execution.id, 'Iteration')
    store.transition(iteration.id, Lifecycle.RUNNING)
    op = store.create_operation(iteration.id, 'Inference')
    store.transition(op.id, Lifecycle.RUNNING)
    occurrence = OccurrenceTiming('worker-clock', 100, 300, 'trace', 1, None)
    store.record_operation_occurrence(op.id, occurrence)
    store.transition(op.id, Lifecycle.COMPLETED)
    store.transition(iteration.id, Lifecycle.COMPLETED)
    store.transition(execution.id, Lifecycle.COMPLETED)
    solver = store.create_execution(context.id, 'solver analysis')
    store.transition(solver.id, Lifecycle.RUNNING); store.transition(solver.id, Lifecycle.COMPLETED)
    window.update_action_states()
    panel = window.history_panel
    assert panel.items[op.id].parent() is panel.items[iteration.id]
    panel.filter.setCurrentText('Solver')
    assert panel.items[execution.id].isHidden() and not panel.items[solver.id].isHidden()
    assert panel.select_record(op.id)
    assert window.canvas.source_image is None
    assert diagnostics.currentWidget() is live_tab
    assert performance.historical
    assert performance.inspector.title.text().startswith('Inference')
    assert window.history_timeline.panel is timeline
    projected = performance.tree.topLevelItem(0)
    execution_key = performance.selected_key
    selected = timeline.selected_identity
    performance.tree.setCurrentItem(projected)
    assert window.history_viewer.record.id == execution.id
    assert timeline.selected_identity[0].startswith('lifecycle:')
    performance.tree.setCurrentItem(projected.child(0))
    assert window.history_viewer.record.id == iteration.id
    performance.tree.setCurrentItem(projected.child(1))
    assert window.history_viewer.record.id == iteration.id
    performance.tree.setCurrentItem(performance._items[execution_key])
    assert window.history_viewer.record.id == op.id and timeline.selected_identity == selected
    assert performance.tree.topLevelItem(0) is projected
    timeline = window.history_timeline.panel
    assert timeline.jobs.count() == 2
    assert timeline.canvas.trace.root.name.startswith('Measured interval bounds')
    assert timeline.canvas.trace.spans[1].duration_ms == 0.0002
    assert 'separately by clock domain' in window.history_timeline.summary.text()
    panel.filter.setCurrentText('Recognition')
    for direction in ('Oldest first', 'Newest first'):
        assert panel.order_button.toolTip().startswith(direction)
        panel.items[iteration.id].setExpanded(False)
        timeline.span_selected.emit(timeline.active_trace_id, 1)
        assert panel.filter.currentText() == 'Recognition'
        assert panel.items[iteration.id].isExpanded()
        assert panel.tree.currentItem() is panel.items[op.id]
        assert window.history_viewer.record.id == op.id
        panel.order_button.click()
    panel.return_to_live()
    assert timeline.canvas.time_range == live_view[3]
    left, width = timeline.overview._axis()
    assert timeline.overview._window() == (left + width / 4, left + 3 * width / 4)


def test_historical_gameplay_shows_report_and_recognition(app, game):
    w = game.window
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.gameplay_controller.start()
    wait_for_gameplay(w)
    execution, = w.history_recorder.repository.store.children(context.id)
    w.history_panel.select_record(execution.id)
    props = w.history_inspector.properties
    names = [props.topLevelItem(i).text(0) for i in range(props.topLevelItemCount())]
    for prefix in ('gameplay_plan', 'gameplay_execution_report', 'recognition_cells', 'solver_result'):
        assert any(name.startswith(prefix) for name in names)
    assert not w.actions['play_next_step'].isEnabled()


def test_history_presentation_and_refresh_preferences(window, tmp_path):
    from recognition_lab.execution import Outcome

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    panel = window.history_panel
    acquisition, = store.children(context.id)
    assert panel.items[context.id].text(0) == f'board.png · {context.readable_id}'
    assert panel.items[acquisition.id].text(0) == f'Open image · {acquisition.readable_id}'
    assert panel.items[context.id].isExpanded()
    assert not panel.items[acquisition.id].isExpanded()
    assert panel.tree.currentItem() is panel.live_item
    panel.items[context.id].setExpanded(False)
    panel.items[acquisition.id].setExpanded(True)
    names = {
        'all recognition': 'Run All',
        'yolo recognition': 'Detection',
        'geometry recognition': 'Geometry recognition',
        'cell recognition': 'Cell recognition',
        'numeric recognition': 'Numeric recognition',
        'solver analysis': 'Analyze board',
        'gameplay': 'Play next step',
        'recapture and analyze': 'Recapture and analyze',
        'Custom analysis': 'Custom analysis',
    }
    executions = [store.create_execution(context.id, name) for name in names]
    run = executions[0]
    store.transition(run.id, Lifecycle.RUNNING)
    first = store.create_operation(run.id, 'Detection')
    second = store.create_operation(run.id, 'Geometry recognition')
    store.transition(first.id, Lifecycle.RUNNING)
    store.transition(first.id, Lifecycle.FAILED)
    store.transition(second.id, Lifecycle.SKIPPED)
    store.transition(run.id, Lifecycle.COMPLETED, outcome=Outcome('no_grid', 'No usable grid'))
    newer = recorder.record_capture(window.session.frame, region=False)
    window.update_action_states()

    assert [panel.tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole) for i in range(1, 3)] == [
        context.id, newer.id,
    ]
    assert panel.items[newer.id].isExpanded()
    older_item = panel.items[context.id]
    assert not older_item.isExpanded()
    assert panel.items[acquisition.id].isExpanded()
    assert panel.tree.currentItem() is panel.live_item
    assert [older_item.child(i).data(0, Qt.ItemDataRole.UserRole) for i in range(older_item.childCount())] == [
        acquisition.id, *(execution.id for execution in executions),
    ]
    for execution, label in zip(executions, names.values()):
        item = panel.items[execution.id]
        assert item.text(0) == f'{label} · {execution.readable_id}'
        assert not item.isExpanded()
        assert not item.icon(0).isNull()
    item = panel.items[run.id]
    assert item.child(0).text(0) == f'Detection · {first.readable_id}'
    assert item.child(1).text(0) == f'Geometry recognition · {second.readable_id}'
    assert 'Lifecycle: Failed' in item.child(0).toolTip(0)
    assert 'Lifecycle: Skipped' in item.child(1).toolTip(0)
    for detail in (
        'Record: Run All', run.readable_id, run.id, 'Source: board.png', 'Lifecycle: Completed',
        'Outcome: no_grid (No usable grid)', 'Created:', 'Started:', 'Finished:', 'Lifecycle duration:',
    ):
        assert detail in item.toolTip(0)
    assert panel.select_record(run.id)
    assert panel.summary.text() == f'Run All · {run.readable_id} · Completed · Outcome: no_grid'
    panel.refresh()
    assert panel.tree.currentItem().data(0, Qt.ItemDataRole.UserRole) == run.id
    assert run.id not in panel.summary.text()


def test_live_and_filter_navigation(window, tmp_path):
    from recognition_lab.recognition.trace import TraceRecorder

    panel = window.history_panel

    def assert_live():
        assert panel.tree.topLevelItem(0) is panel.live_item
        assert panel.live_item.data(0, Qt.ItemDataRole.UserRole) is None
        assert not panel.live_item.isHidden()
        assert panel.tree.currentItem() is panel.live_item
        assert not window.history_viewer.active
        assert not panel.live_button.isEnabled()
        assert window.history_timeline.panel is window.diagnostics_panel.timeline
        assert not window.performance_panel.historical
        assert panel.summary.text().startswith('Live view')

    categories = [panel.filter.itemText(i) for i in range(panel.filter.count())]
    assert categories == ['All', 'Acquisition', 'Recognition', 'Solver', 'Gameplay']
    for category in categories:
        panel.filter.setCurrentText(category)
        assert_live()

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    images = [recorder.acquisition_execution_id]
    for region, name in ((False, 'Capture Screen'), (True, 'Capture Region')):
        trace = TraceRecorder()
        with trace.span(name):
            pass
        recorder.record_capture(window.session.frame, region=region, trace=trace.snapshot())
        images.append(recorder.acquisition_execution_id)
    recognition = store.create_execution(context.id, 'all recognition')
    solver = store.create_execution(context.id, 'solver analysis')
    gameplay = store.create_execution(context.id, 'gameplay')
    recapture = store.create_operation(gameplay.id, 'Capture Screen')
    panel.refresh()

    for category in categories:
        panel.filter.setCurrentText(category)
        assert_live()
        for identity in images:
            assert panel.items[identity].isHidden() == (category not in ('All', 'Acquisition'))
        assert panel.items[gameplay.id].isHidden() == (category not in ('All', 'Gameplay'))
        assert panel.items[recapture.id].parent() is panel.items[gameplay.id]

    panel.filter.setCurrentText('All')
    assert panel.select_record(recognition.id)
    panel.filter.setCurrentText('Recognition')
    assert panel.tree.currentItem() is panel.items[recognition.id]
    assert window.history_viewer.record.id == recognition.id
    assert panel.select_record(recognition.id)
    assert panel.filter.currentText() == 'Recognition'
    panel.filter.setCurrentText('Solver')
    assert_live()
    assert panel.select_record(solver.id)
    assert panel.filter.currentText() == 'Solver'
    assert panel.select_record(recapture.id)
    assert panel.filter.currentText() == 'All'
    assert panel.items[gameplay.id].isExpanded()
    assert panel.tree.currentItem() is panel.items[recapture.id]
    assert window.history_viewer.record.id == recapture.id
    panel.tree.setCurrentItem(panel.live_item)
    assert_live()

    window.capture_in_progress = True
    try:
        panel.tree.setCurrentItem(panel.items[recognition.id])
        assert_live()
        assert not panel.select_record(recognition.id)
        assert_live()
    finally:
        window.capture_in_progress = False

    assert panel.select_record(recognition.id)
    store.clear_history()
    window.update_action_states()
    assert_live()
    assert not panel.items
    assert not panel.clear_button.isEnabled()
    assert not panel.select_record(recognition.id)


def test_history_snapshot_refresh_and_scroll(app, window, tmp_path):
    from PySide6.QtWidgets import QHeaderView, QStyle
    from recognition_lab.execution import Outcome
    from recognition_lab.execution.timing import OccurrenceTiming

    recorder, context = prepare(window, tmp_path)
    store = recorder.repository.store
    panel = window.history_panel
    execution = store.create_execution(context.id, 'all recognition')
    operation = store.create_operation(execution.id, 'Detection')
    for index in range(100):
        store.create_execution(context.id, f'Recognition {index}')
    panel.refresh()
    assert panel.select_record(operation.id)
    parent = panel.items[execution.id]
    panel.filter.setCurrentText('Solver')
    panel.filter.setCurrentText('Recognition')
    assert parent.isExpanded()
    assert panel.select_record(operation.id)
    selected = panel.items[operation.id]
    panel.refresh()
    assert panel.items[operation.id] is selected

    window.explorer_tabs.setCurrentWidget(panel)
    window.show()
    panel.tree.header().setStretchLastSection(False)
    panel.tree.header().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
    panel.tree.setColumnWidth(0, 2000)
    app.processEvents()
    bars = panel.tree.verticalScrollBar(), panel.tree.horizontalScrollBar()
    assert all(bar.maximum() > 1 for bar in bars)
    for bar in bars:
        bar.setValue(1)

    store.transition(execution.id, Lifecycle.RUNNING)
    store.transition(operation.id, Lifecycle.RUNNING)
    panel.refresh()
    assert panel.items[operation.id] is not selected
    assert panel.items[execution.id].isExpanded()
    assert panel.summary.text().endswith(' · Running')
    icon = panel.tree.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay)
    assert panel.items[operation.id].icon(0).pixmap(16, 16).toImage() == icon.pixmap(16, 16).toImage()
    app.processEvents()
    assert [bar.value() for bar in bars] == [1, 1]

    running_item = panel.items[operation.id]
    timing = OccurrenceTiming('worker-clock', 100, 300, 'trace', 1, None)
    store.record_operation_occurrence(operation.id, timing)
    panel.refresh()
    assert panel.items[operation.id] is not running_item
    assert 'Measured duration: 0.0002 ms' in panel.items[operation.id].toolTip(0)

    store.transition(operation.id, Lifecycle.COMPLETED, outcome=Outcome('ok'))
    store.transition(execution.id, Lifecycle.COMPLETED)
    panel.filter.setCurrentText('Solver')
    extra = store.create_execution(context.id, 'solver analysis')
    panel.refresh()
    panel.filter.setCurrentText('Recognition')
    assert panel.items[execution.id].isExpanded()
    assert panel.tree.currentItem() is panel.live_item
    assert panel.items[extra.id].isHidden()
    assert panel.select_record(operation.id)
    item = panel.items[operation.id]
    assert 'Outcome: ok' in panel.summary.text()
    assert 'Lifecycle duration:' in item.toolTip(0)
    assert 'Measured duration:' in item.toolTip(0)
    store.create_execution(context.id, 'new recognition')
    panel.refresh()
    assert panel.tree.currentItem() is panel.items[operation.id]
    assert window.history_viewer.record.id == operation.id

    window.clear_history()
    assert panel.tree.currentItem() is panel.live_item
    assert not window.history_viewer.active and not panel.items


def test_history_label_without_readable_identity(window, tmp_path):
    from dataclasses import replace
    from recognition_lab.inspection.history_panel import _presentation

    recorder, context = prepare(window, tmp_path)
    record = recorder.repository.store.get(recorder.acquisition_execution_id)
    label, summary, tooltip = _presentation(replace(record, readable_id=None), context)
    assert label == 'Open image'
    assert summary == 'Open image · Completed'
    assert record.id in tooltip and 'Readable ID' not in tooltip


def test_selected_history_refreshes_relationships_and_snapshots(window, tmp_path, monkeypatch):
    recorder, context = prepare(window, tmp_path)
    repo = recorder.repository
    store = repo.store
    run = store.create_execution(context.id, 'all recognition')
    store.add_input(run.id, store.initial_artifacts(context.id)[0].id)
    panel, viewer = window.history_panel, window.history_viewer
    frame = window.session.frame
    assert panel.select_record(run.id)
    saved = viewer.saved
    original_payload = repo.payload
    reads = []

    def payload(identity):
        reads.append(identity)
        return original_payload(identity)

    def inference(*args):
        raise AssertionError('Historical inspection invoked inference')

    monkeypatch.setattr(repo, 'payload', payload)
    monkeypatch.setattr(window.pipeline, 'detect', inference)
    monkeypatch.setattr(window.solver_controller, 'run', inference)
    second = repo.record_image_observation(context.id, frame.image)
    store.add_input(run.id, second.id)
    panel.refresh()
    assert window.content_label.text() == 'Historical · Image unavailable'
    assert reads == []
    repo.link_result(run.id, disposition='partial', source_id=second.id)
    panel.refresh()
    assert reads == [second.id]
    updated = store.transition(run.id, Lifecycle.RUNNING)
    panel.refresh()
    assert viewer.record is updated
    panel.refresh()
    assert reads == [second.id]
    assert viewer.saved is saved and window.session.frame is frame
    store.transition(run.id, Lifecycle.COMPLETED)
    repo.clear()
    panel.refresh()
    assert not viewer.active and window.session.frame is frame



def test_shared_source_keeps_viewport_across_artifact_references(window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    repo = recorder.repository
    first, _ = repo.store.initial_artifacts(context.id)
    second = repo.record_source_observation(context.id, window.session.frame)
    execution = repo.store.create_execution(context.id, 'Detection')
    repo.link_result(execution.id, disposition='partial', source_id=second.id)

    viewer, canvas = window.history_viewer, window.canvas
    viewer.select(context.id)
    image = canvas.source_image
    canvas.set_transform(ViewportTransform(2, 7, 11))
    transform = canvas.transform
    viewer.select(execution.id)
    assert first.id != second.id and viewer._image_key[0] == second.id
    assert canvas.source_image is image and canvas.transform == transform
    viewer.return_to_live()

def test_observation_switch_and_late_payload_refresh(app, window, tmp_path, monkeypatch):
    from recognition_lab.recognition.results import Detection, DetectionResult

    recorder, context = prepare(window, tmp_path)
    repository = recorder.repository
    store = repository.store
    first, _ = store.initial_artifacts(context.id)
    second = repository.record_image_observation(context.id, window.session.frame.image)
    execution = store.create_execution(context.id, 'all recognition')
    for image in (first, second):
        store.add_input(execution.id, image.id)
    detection = store.create_operation(execution.id, 'Detection', category='detection')
    store.add_input(detection.id, first.id)
    output = store.create_artifact(context.id, 'recognition_detection', producer_id=detection.id)
    snapshot = DetectionResult((Detection('grid', .8, (2, 3, 8, 10)),))
    # This result has two image sources and is never eligible for either view.
    repository.record_result_payload(context.id, 'recognition_detection', snapshot, producer_id=execution.id)

    repository.link_result(execution.id, disposition='partial', source_id=first.id, artifacts=(output.id,))
    panel, history, canvas = window.history_panel, window.history_viewer, window.canvas
    assert panel.select_record(execution.id)
    assert canvas.visualization is None
    image = canvas.source_image
    transform = ViewportTransform(2, 7, 11)
    canvas.set_transform(transform)
    calls = []
    payload = repository.payload

    def read(identity):
        calls.append(identity)
        return payload(identity)

    monkeypatch.setattr(repository, 'payload', read)
    repository.register_payload(output.id, snapshot)
    history.refresh()
    assert output.id in calls and not {first.id, second.id}.intersection(calls)
    assert canvas.source_image is image and canvas.transform == transform
    assert canvas.visualization is not None and window.layer_widgets['detections'].isEnabled()

    assert history.prepared.detections == snapshot.detections
    assert history._image_key[0] == first.id
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Yes)
    panel.clear_button.click()
    assert not history.active and history.prepared is None and not panel.items


def test_incompatible_attempts_on_one_observation_are_not_combined(window, tmp_path):
    from recognition_lab.recognition.results import Detection, DetectionResult

    recorder, context = prepare(window, tmp_path)
    repository = recorder.repository
    store = repository.store
    image, _ = store.initial_artifacts(context.id)
    execution = store.create_execution(context.id, 'all recognition')
    store.add_input(execution.id, image.id)
    store.transition(execution.id, Lifecycle.RUNNING)
    for confidence in (.8, .9):
        operation = store.create_operation(execution.id, 'Detection', category='detection')
        store.add_input(operation.id, image.id)
        repository.record_result_payload(
            context.id, 'recognition_detection',
            DetectionResult((Detection('grid', confidence, (2, 3, 8, 10)),)),
            producer_id=operation.id)
    for status in (Lifecycle.FAILED, Lifecycle.SKIPPED, Lifecycle.CANCELLED):
        operation = store.create_operation(execution.id, 'Geometry', category='geometry')
        if status == Lifecycle.FAILED:
            store.transition(operation.id, Lifecycle.RUNNING)
        store.transition(operation.id, status)
        assert window.history_panel.select_record(operation.id)
        assert window.canvas.visualization is None

    assert window.history_panel.select_record(execution.id)
    assert window.canvas.visualization is None
    first, second, *_ = store.children(execution.id)
    for operation in (first, second):
        assert window.history_panel.select_record(operation.id)
        assert not window.history_viewer.prepared.detections
        assert window.history_viewer.record.id == operation.id
        assert window.canvas.source_image is None


def test_history_order_switch_refresh_and_persistence(app, window, tmp_path, widget_parent):
    from PySide6.QtCore import QSettings
    from recognition_lab.execution import Outcome
    from recognition_lab.inspection.history_panel import HistoryPanel

    recorder, context = prepare(window, tmp_path)
    repository = recorder.repository
    store = repository.store
    panel = window.history_panel
    acquisition, = store.children(context.id)
    second_context = recorder.record_capture(window.session.frame, region=False)
    store.create_execution(second_context.id, 'geometry recognition')
    run = store.create_execution(context.id, 'all recognition')
    other_run = store.create_execution(context.id, 'cell recognition')
    iteration = store.create_iteration(run.id, 'First')
    other_iteration = store.create_iteration(run.id, 'Second')
    first = store.create_operation(iteration.id, 'First')
    second = store.create_operation(iteration.id, 'Second')
    panel.filter.setCurrentText('Recognition')
    assert panel.select_record(first.id)
    panel.items[second_context.id].setExpanded(False)
    window.explorer_tabs.setCurrentWidget(panel)
    window.show()
    app.processEvents()

    def assert_order(newest, extra=()):
        assert panel.tree.topLevelItem(0) is panel.live_item
        for parent, expected in (
            (None, (context, second_context)),
            (context, (acquisition, run, other_run, *extra)),
            (run, (iteration, other_iteration)),
            (iteration, (first, second)),
        ):
            order = tuple(record.id for record in expected)
            parent_id = repository.session.id if parent is None else parent.id
            assert tuple(record.id for record in store.children(parent_id)) == order
            item = panel.tree.invisibleRootItem() if parent is None else panel.items[parent.id]
            offset = int(parent is None)
            assert tuple(item.child(i).data(0, Qt.ItemDataRole.UserRole)
                         for i in range(offset, item.childCount())) == (order[::-1] if newest else order)
        assert panel.tree.currentItem() is panel.items[first.id]
        assert panel.items[iteration.id].isExpanded()
        assert not panel.items[second_context.id].isExpanded()
        assert not panel.items[second_context.id].isHidden()
        assert panel.filter.currentText() == 'Recognition'
        assert panel.items[acquisition.id].isHidden()

    assert window.app_settings.value('history/order') is None
    assert_order(False)
    for newest in (True, False, True):
        panel.order_button.click()
        assert_order(newest)
        assert panel.tree.viewport().rect().intersects(panel.tree.visualItemRect(panel.items[first.id]))

    store.transition(run.id, Lifecycle.RUNNING)
    store.transition(iteration.id, Lifecycle.RUNNING)
    store.transition(first.id, Lifecycle.RUNNING)
    store.transition(first.id, Lifecycle.COMPLETED, outcome=Outcome('ok'))
    store.transition(second.id, Lifecycle.SKIPPED)
    store.transition(iteration.id, Lifecycle.COMPLETED)
    store.transition(other_iteration.id, Lifecycle.SKIPPED)
    store.transition(run.id, Lifecycle.COMPLETED)
    extra = (store.create_execution(context.id, 'numeric recognition'),)
    panel.refresh()
    assert_order(True, extra)
    panel.order_button.click()
    assert_order(False, extra)
    panel.order_button.click()

    window.app_settings.sync()
    reopened_settings = QSettings(window.app_settings.fileName(), QSettings.Format.IniFormat)
    reopened = HistoryPanel(repository, widget_parent, settings=reopened_settings)
    assert reopened.order_button.toolTip().startswith('Newest first')
    assert reopened.tree.topLevelItem(1) is reopened.items[second_context.id]
    window.clear_history()
    assert panel.tree.currentItem() is panel.live_item
    assert reopened_settings.value('history/order') == 'newest_first'
    reopened_settings.setValue('history/order', 'unsupported')
    fallback = HistoryPanel(repository, widget_parent, settings=reopened_settings)
    assert fallback.order_button.toolTip().startswith('Oldest first')


@pytest.mark.parametrize('conflict', ['image', 'recognition_cells', 'recognition_geometry'])
def test_recorded_solver_overlay_uses_bound_grid_and_observation(app, window, tmp_path, monkeypatch, conflict):
    from dataclasses import replace
    from fractions import Fraction

    from cell_recognition.labels import VISIBLE_CLASSES

    from recognition_lab.gameplay import select_guess
    from tests.support.cells import board, grids_result, recognition

    monkeypatch.setattr(window.lifecycle_controller, 'update_loaded', lambda: None)
    recorder, context = prepare(window, tmp_path)
    repo = recorder.repository
    store = repo.store
    frame = window.session.frame
    first, second = board(), board(offset=5)
    for prediction in (first, second):
        prediction.extraction_valid[:] = True
        prediction.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
    first.extraction_valid[0, 1] = False
    source = grids_result(first, second)
    from recognition_lab.recognition.results import Detection
    from tests.support.numeric import numeric_value

    source.detections.extend([
        Detection('game_region', .9, (7, 0, 16, 16)),
        Detection('mine_counter', .9, (9, 10, 15, 15)),
    ])
    window.pipeline.numeric, window.pipeline.numeric_id = object(), 4
    window.pipeline.recognize_numeric = lambda image, result, index: numeric_value(image, result, index, '1')
    for grid in source.grids:
        candidate = grid.compact_result.candidate_geometry
        candidate.x_indices, candidate.y_indices = (0, 3), (0, 2)
    window.pipeline.phase, window.pipeline.phase_id = object(), 2
    window.pipeline.cell, window.pipeline.cell_id = object(), 3
    window.pipeline.detect = lambda *args: source
    window.pipeline.geometry = lambda *args: source
    window.pipeline.recognize_cells = lambda image, result, grid: recognition(
        image, result, grid, (first, second)[grid.detection_index])
    window.recognition_controller.run('all')
    deliver(app, window.operations)
    run, = recognition_executions(store, context)
    selection = window.session.selection
    owners = tuple(selection.snapshot.id_for_grid(grid) for grid in source.grids)
    selection.select(owners[1])
    window.solver_controller.run()
    _, solver_run = recognition_executions(store, context)
    # The worker has been dispatched. Move to the other equal-sized grid
    # before delivering its result. Both grids have identical logical cells.
    selection.select(owners[0])
    deliver(app, window.operations)
    live_result = window.solver_controller.result_for(owners[1])
    assert live_result is not None and selection.geometry_id() == owners[0]

    inputs = {ref.artifact_type: ref for ref in store.input_artifacts(solver_run.id)}
    assert inputs.keys() == {'image', 'recognition_detection', 'recognition_geometry',
                             'recognition_cells', 'solver_input'}
    assert inputs['image'] == store.initial_artifacts(context.id)[0]
    assert inputs['recognition_cells'] in store.execution_output_artifacts(run.id)
    assert repo.payload(inputs['recognition_cells'].id).detection_index == 1
    board = repo.payload(inputs['solver_input'].id)
    assert board is live_result.logical_board
    assert board.cells == ((-1, -1, -1), (-1, -1, -1)) and board.total_mines == 1
    outputs = {ref.artifact_type: ref for ref in store.output_artifacts(solver_run.id)}
    assert outputs.keys() == {'solver_result', 'solver_trace'}
    link, = store.get(solver_run.id).recognition_results
    assert link.disposition == 'accepted' and link.source_id == inputs['image'].id
    assert set(link.artifact_ids) == {outputs['solver_result'].id,
                                    *(artifact.id for kind, artifact in inputs.items() if kind != 'image'),
                                    *(item.id for item in store.execution_output_artifacts(run.id)
                                      if item.artifact_type == 'recognition_numeric')}
    evidence = repo.payload(outputs['solver_result'].id)
    assert evidence is live_result.evidence and evidence.analysis is live_result.analysis
    assert evidence.cell is repo.payload(inputs['recognition_cells'].id)
    assert evidence.analysis.probabilities[0] == ((0, 0), Fraction(1, 6))
    assert evidence.mine_count.numeric is selection.numeric_results[4].evidence

    mismatched_cell = next(ref for ref in store.execution_output_artifacts(run.id)
                           if ref.artifact_type == 'recognition_cells' and ref != inputs['recognition_cells'])
    with pytest.raises(ValueError, match='different cell recognition'):
        repo.record_solver(context.id, evidence, inputs['solver_input'].id, mismatched_cell.id)
    fitted = inputs['recognition_geometry']
    wrong_grid = repo.record_geometry(
        repo.payload(fitted.id), replace(repo.geometry_binding(fitted.id),
                                         grid_indices=(0,), detection_indices=(0,)))
    wrong_binding = repo.record_cells(evidence.cell, inputs['image'].id,
                                      detection_id=inputs['recognition_detection'].id, geometry_id=wrong_grid.id)
    with pytest.raises(ValueError, match='incompatible upstream recognition'):
        repo.record_solver(context.id, evidence, inputs['solver_input'].id, wrong_binding.id)


    def inference(*args, **kwargs):
        pytest.fail('History must only read recorded results')

    monkeypatch.setattr(window.pipeline, 'recognize_cells', inference)
    monkeypatch.setattr(window.solver_controller, 'run', inference)
    monkeypatch.setattr('recognition_lab.solver_controller.analyze_board', inference)
    assert selection.select_cell(1, 1)
    live_selection = selection.selected, selection.selected_cell
    records = store.children(context.id)
    transform = ViewportTransform(2, 19, 27)
    window.canvas.set_transform(transform)
    panel, viewer = window.history_panel, window.history_viewer
    window.solver_overlay.setChecked(False)
    window.solver_probability_labels.setChecked(False)
    assert panel.select_record(solver_run.id)
    assert np.array_equal(np.asarray(window.canvas.source_image.convert('RGB')), frame.image)
    assert viewer.prepared.board_indices == (1,)
    prepared = viewer.solver
    assert prepared.detection_index == 1 and prepared.drawable
    assert select_guess(prepared.analysis, prepared.request.recognition.board) == (Fraction(1, 6), (0, 0))
    assert window.solver_dashboard.fields['guess'].text(1) == '16.67%'
    assert [window.solver_dashboard.fields[k].text(1) for k in ('total', 'counter', 'flags')] == ['1', '1', '0']
    historical_transform = window.canvas.transform
    inspector = window.inspector_controller.cell_inspector
    history_image = window.canvas.source_image
    point = QPointF(*historical_transform.to_viewport(8, 2))
    left = Qt.MouseButton.LeftButton
    no_modifier = Qt.KeyboardModifier.NoModifier
    window.canvas.mousePressEvent(QMouseEvent(
        QEvent.Type.MouseButtonPress, point, point, left, left, no_modifier))
    window.canvas.mouseReleaseEvent(QMouseEvent(
        QEvent.Type.MouseButtonRelease, point, point, left, Qt.MouseButton.NoButton, no_modifier))
    cell_identity, cell = viewer.selected_cell
    assert cell == (0, 0)
    assert cell_identity == window.result_tree_controller.current_identity()
    assert viewer.presentation.resolve(cell_identity).detection_index == 1
    assert window.inspector_pages.currentWidget() is inspector
    assert '1/6 (exact)' in inspector.solver_summary.text()
    assert 'Historical · read-only' in inspector.summary.text()
    assert 'Maximum canonical probability: 0.5' in inspector.summary.text()
    assert 'Source rectangle' in inspector.summary.text()
    assert inspector.preview_title.text() == 'Extracted model input (32 × 32 RGB)'
    assert window.canvas.source_image is history_image
    assert window.canvas.transform == historical_transform
    window.history_panel.order_button.click()
    assert viewer.selected_cell == (cell_identity, cell)
    assert window.solver_overlay.isEnabled() and window.solver_probability_labels.isEnabled()
    window.solver_overlay.setChecked(True)
    window.solver_probability_labels.setChecked(True)
    import skia
    from recognition_lab.viewer.solver_visualization import draw_solver_overlay
    passes = []

    def draw_overlay(canvas, result, **options):
        edges = tuple(result.request.recognition.board.x_edges)
        passes.append((edges, options.get('fills', True), options.get('labels', False)))
        draw_solver_overlay(canvas, result, **options)

    monkeypatch.setattr('recognition_lab.inspection.history_viewer.draw_solver_overlay', draw_overlay)
    surface = skia.Surface(320, 200)
    surface.getCanvas().scale(10, 10)
    outlines = []
    monkeypatch.setattr('recognition_lab.inspection.history_viewer.draw_cell_outline',
                        lambda canvas, bounds, *scale: outlines.append(bounds))
    window.canvas.visualization(surface.getCanvas(), 10, 1)
    assert outlines == [(7.25, 1.5, 9.5, 3.25)]
    assert viewer.selected_cell == (cell_identity, cell)
    assert passes == [(tuple(second.x_edges), True, False), (tuple(second.x_edges), False, True)]
    viewer.presentation.select(viewer.presentation.geometry_id(0))
    assert not window.solver_overlay.isEnabled()
    window.canvas.visualization(surface.getCanvas(), 10, 1)
    assert outlines[-1] is None
    viewer.presentation.select(viewer.presentation.geometry_id(1))
    assert window.solver_overlay.isEnabled()
    panel.order_button.click()
    assert viewer.solver is prepared and window.canvas.transform == historical_transform
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(8, 2))
    assert panel.select_record(run.id)
    assert viewer.selected_cell == (cell_identity, cell)
    assert viewer.solver is None
    assert 'unavailable' in inspector.solver_summary.text()
    viewer.presentation.select(viewer.presentation.overview)
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(8, 2))
    assert viewer.selected_cell == (cell_identity, cell)
    viewer.presentation.select(viewer.presentation.overview)
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(4.5, 2))
    first_identity, first_cell = viewer.selected_cell
    assert first_cell == (0, 1)
    assert viewer.presentation.resolve(first_identity).detection_index == 0
    assert 'Extraction: invalid' in inspector.summary.text()
    assert inspector.prediction_layout.count() == 0
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(8.25, 3.25))
    assert viewer.selected_cell == (first_identity, (1, 2))
    widgets = [inspector.prediction_layout.itemAt(i).widget()
               for i in range(inspector.prediction_layout.count())]
    assert any(widget.layout() is None and widget.text() == 'Invalid probability mass: 0.125'
               for widget in widgets)
    titles = [widget.layout().itemAt(0).widget().text() for widget in widgets if widget.layout() is not None]
    assert 'canonical visible probabilities' in titles[0]
    assert titles[1:] == ['Surface head probabilities', 'Content head probabilities']
    assert store.children(context.id) == records
    assert (selection.selected, selection.selected_cell) == live_selection
    panel.return_to_live()
    assert (selection.selected, selection.selected_cell) == live_selection
    assert 'Extracted model input' in inspector.preview_title.text()
    assert selection.geometry_id() == owners[0] and window.session.frame is frame
    assert window.solver_controller.result_for(owners[1]) is live_result
    assert not window.solver_overlay.isChecked() and not window.solver_probability_labels.isChecked()
    assert window.canvas.transform == transform

    assert panel.select_record(run.id)
    viewer.presentation.select(viewer.presentation.overview)
    window.canvas.clicked.emit(window.canvas.transform.to_viewport(8, 2))
    assert viewer.selected_cell == (cell_identity, cell)

    window.solver_dashboard.use_global_mine_count.setChecked(False)
    selection.clear_numeric()
    assert panel.select_record(solver_run.id)
    assert [window.solver_dashboard.fields[k].text(1) for k in ('total', 'counter', 'flags')] == ['1', '1', '0']

    assert panel.select_record(run.id)

    # Conflicting inputs suppress placement and keep the board-level result available.
    if conflict == 'image':
        conflicting = repo.record_image_observation(context.id, np.full_like(frame.image, 42))
    elif conflict == 'recognition_cells':
        conflicting = next(ref for ref in store.execution_output_artifacts(run.id)
                           if ref.artifact_type == conflict and ref != inputs[conflict])
    else:
        geometry = inputs[conflict]
        conflicting = repo.record_geometry(repo.payload(geometry.id), repo.geometry_binding(geometry.id))
    store.add_input(solver_run.id, conflicting.id)
    panel.refresh()
    assert panel.select_record(solver_run.id)
    assert viewer.solver is None and not window.solver_overlay.isEnabled()
    if cell_identity in viewer.presentation.cell_boards:
        window.canvas.clicked.emit(window.canvas.transform.to_viewport(8, 2))
        assert 'unavailable' in inspector.solver_summary.text()
    else:
        assert viewer.selected_cell is None
    assert 'image provenance unavailable' in window.solver_dashboard.status.text()
    assert '6 unresolved' in window.solver_dashboard.fields['counts'].text(1)


def test_selected_input_context_refreshes_observation_references_and_availability(window, tmp_path):
    recorder, context = prepare(window, tmp_path)
    repo = recorder.repository
    first, *_ = repo.store.initial_artifacts(context.id)
    panel, viewer, canvas = window.history_panel, window.history_viewer, window.canvas
    assert panel.select_record(context.id)
    presentation = viewer.presentation
    image = canvas.source_image
    transform = ViewportTransform(2, 7, 11)
    canvas.set_transform(transform)

    second = repo.record_image_observation(context.id, np.full_like(window.session.frame.image, 42))
    execution = repo.store.create_execution(context.id, 'all recognition')
    repo.link_result(execution.id, disposition='partial', source_id=second.id)
    panel.refresh()
    assert viewer.presentation is presentation and canvas.source_image is image
    assert canvas.transform == transform
    assert viewer._image_key == (first.id, True)
    assert context.source_description in window.content_label.text()

    pixels = repo._payloads.pop(first.id)
    panel.refresh()
    assert viewer._image_key == (first.id, False) and canvas.source_image is None
    assert window.content_label.text() == 'Historical · Image unavailable'
    assert panel.tree.currentItem() is panel.items[context.id]

    repo._payloads[first.id] = pixels
    panel.refresh()
    assert viewer._image_key == (first.id, True)
    np.testing.assert_array_equal(np.asarray(canvas.source_image.convert('RGB')), window.session.frame.image)

    assert panel.select_record(execution.id)
    assert viewer._image_key == (second.id, True)
    assert second.id in window.content_label.text()
    np.testing.assert_array_equal(np.asarray(canvas.source_image.convert('RGB')), repo.payload(second.id))
