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


def test_history_selector_and_source_restoration_across_relayouts(app, window, tmp_path):
    toolbar = window.viewer_toolbar
    history = window.history_viewer
    assert toolbar.widgetForAction(history.mode_action) is history.mode
    assert not history.mode_action.isVisible()
    _, context = prepare(window, tmp_path)
    window.resize(1650, 900)
    window.show()
    app.processEvents()
    transform = ViewportTransform(2, 19, 27)
    window.canvas.set_transform(transform)
    live_image = window.canvas.source_image
    for _ in range(2):
        assert window.history_panel.select_record(context.id)
        assert history.active and history.mode_action.isVisible()
        assert history.mode.count() == 1 and history.mode.currentIndex() == 0
        assert history.mode.currentText().startswith('Input image')
        for width in (420, 1650):
            window.resize(width, 900)
            toolbar.layout().activate()
            app.processEvents()
        assert history.mode.isVisible()
        assert np.array_equal(np.asarray(window.canvas.source_image.convert('RGB')), window.session.frame.image)

        window.history_panel.return_to_live()
        assert not history.active and not history.mode_action.isVisible()
        app.processEvents()
        assert history.mode.isHidden()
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
    assert panel.tree.currentItem() is None
    panel.items[context.id].setExpanded(False)
    panel.items[acquisition.id].setExpanded(True)
    names = {
        'all recognition': 'Run All',
        'yolo recognition': 'Detection',
        'geometry recognition': 'Geometry recognition',
        'cell recognition': 'Cell recognition',
        'numeric recognition': 'Numeric recognition',
        'dense inspection': 'Dense inspection',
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

    assert [panel.tree.topLevelItem(i).data(0, Qt.ItemDataRole.UserRole) for i in range(2)] == [
        newer.id, context.id,
    ]
    assert panel.items[newer.id].isExpanded()
    older_item = panel.items[context.id]
    assert not older_item.isExpanded()
    assert panel.items[acquisition.id].isExpanded()
    assert panel.tree.currentItem() is None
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
