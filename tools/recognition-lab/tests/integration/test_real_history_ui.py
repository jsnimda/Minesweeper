import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMessageBox
from recognition_lab.execution import Lifecycle
from tests.integration.test_capture_continuation import window
from tests.integration.test_gameplay_workflow import game, drain
from tests.integration.test_recognition_history import prepare, recognition_executions
from tests.support.operations import deliver
from recognition_lab.recognition.results import RecognitionResult
from recognition_lab.viewer.viewport import ViewportTransform


def test_viewer_toolbar_selectors_follow_history_across_relayouts(app, window, tmp_path):
    toolbar = window.viewer_toolbar
    history = window.history_viewer
    live_mode = window.content_mode
    live_action = window.content_mode_action
    history_action = history.mode_action
    assert toolbar.widgetForAction(live_action) is live_mode
    assert toolbar.widgetForAction(history_action) is history.mode
    assert live_action.isVisible() and not history_action.isVisible()
    assert history.mode.count() == 0

    window.resize(1650, 900)
    window.show()
    app.processEvents()
    assert live_mode.isVisible() and history.mode.isHidden()

    def check_relayout(active, inactive):
        for width in (420, 1650):
            window.resize(width, 900)
            toolbar.layout().invalidate()
            toolbar.layout().activate()
            app.processEvents()
            assert inactive.isHidden()
        assert active.isVisible()

    check_relayout(live_mode, history.mode)
    _, context = prepare(window, tmp_path)
    live_mode.setCurrentText('Recognized board')
    live_items = tuple(live_mode.itemText(i) for i in range(live_mode.count()))
    for _ in range(2):
        assert window.history_panel.select_record(context.id)
        assert history.active and history_action.isVisible() and not live_action.isVisible()
        assert history.mode.count() == 1 and history.mode.currentIndex() == 0
        assert history.mode.currentText().startswith('Input image')
        check_relayout(history.mode, live_mode)
        assert np.array_equal(np.asarray(window.canvas.source_image.convert('RGB')), window.session.frame.image)

        window.history_panel.return_to_live()
        assert not history.active and live_action.isVisible() and not history_action.isVisible()
        check_relayout(live_mode, history.mode)
        assert live_mode.currentText() == 'Recognized board'
        assert tuple(live_mode.itemText(i) for i in range(live_mode.count())) == live_items
        assert window.viewer_content.kind == 'board' and window.canvas.source_image is None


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
    w.gameplay_controller.start(); drain(app, w)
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
    assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == ['History']
    assert not tabs.tabBar().isEnabled() and w.history_inspector.isEnabled()
    QTest.keyClick(w.history_inspector.properties, Qt.Key.Key_Tab, Qt.KeyboardModifier.ControlModifier)
    assert tabs.currentWidget() is w.history_inspector
    assert w.canvas.source_image is None
    assert 'unavailable' in w.content_label.text().lower()
    assert 'safe' in w.solver_dashboard.fields['counts'].text()
    assert len(w.history_timeline.panel.canvas.trace.spans) == 1
    assert panel.select_record(gameplay.id)
    assert w.history_viewer.mode.count() == 2
    w.history_viewer.mode.setCurrentIndex(1)
    assert np.array_equal(np.asarray(w.canvas.source_image.convert('RGB')), frame.image)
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
    window.recognition_controller.run('yolo'); deliver(app, window.operations)
    current = recorder.current_context
    assert current.id != context.id
    assert recorder.repository.store.children(current.id)[0].status == Lifecycle.COMPLETED


def test_actual_tree_categories_and_operation_timing(app, window, tmp_path):
    from recognition_lab.execution import ConfigurationSnapshot, OccurrenceTiming
    recorder, context = prepare(window, tmp_path)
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
    timeline = window.history_timeline.panel
    assert timeline.jobs.count() == 2
    assert timeline.canvas.trace.root.name.startswith('Measured interval bounds')
    assert timeline.canvas.trace.spans[1].duration_ms == 0.0002
    assert 'separately by clock domain' in window.history_timeline.summary.text()
    panel.return_to_live()


def test_historical_gameplay_shows_report_and_recognition(app, game):
    w = game.window
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.gameplay_controller.start(); drain(app, w)
    execution, = w.history_recorder.repository.store.children(context.id)
    w.history_panel.select_record(execution.id)
    props = w.history_inspector.properties
    names = [props.topLevelItem(i).text(0) for i in range(props.topLevelItemCount())]
    for prefix in ('gameplay_plan', 'gameplay_execution_report', 'recognition_cells', 'solver_result'):
        assert any(name.startswith(prefix) for name in names)
    assert not w.actions['play_next_step'].isEnabled()
