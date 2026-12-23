import numpy as np
"""Real offscreen Qt integration for the new explorer and inspector."""
from PIL import Image
from dataclasses import replace

from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.diagnostics.performance_panel import PerformancePanel
from recognition_lab.diagnostics.performance_tree import execution_measurements, trace_node
from recognition_lab.recognition.trace import TraceRecorder
from recognition_lab.recognition.results import RecognitionResult
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.qt import delete_widget
from tests.diagnostics.test_performance_report import example


def find(tree, label):
    def walk(item):
        if item.text(0).startswith(label):
            return item
        for i in range(item.childCount()):
            found = walk(item.child(i))
            if found is not None:
                return found
    return walk(tree.invisibleRootItem())


def test_tree_details_and_refresh_preserve_expansion_and_selection(app):
    panel = PerformancePanel()
    try:
        grid = example()
        result = RecognitionResult(grids=[grid], timings={'geometry wall ms': 33.})
        recorder = TraceRecorder()
        with recorder.span('Geometry API'):
            with recorder.span('Grid 1'):
                pass
        trace = recorder.snapshot()

        def refresh():
            _, measurement = next(execution_measurements('geometry', result))
            panel.set_executions((trace_node(trace, {1: (measurement,)}),), (trace,))

        refresh()
        root = panel.tree.topLevelItem(0)
        root.setExpanded(False)
        grid_item = find(panel.tree, 'Grid 1')
        panel.tree.setCurrentItem(grid_item)
        properties = panel.inspector.properties
        measurement = find(properties, 'Geometry')
        assert measurement.text(1) == '33.000 ms'
        assert find(properties, 'Predictor interval').text(1) != 'Unavailable'
        key = panel.selected_key
        refresh()
        assert panel.tree.currentItem() is grid_item
        grid.timings['total grid geometry ms'] = 31.
        refresh()
        assert panel.selected_key == key
        assert not panel.tree.topLevelItem(0).isExpanded()
        assert find(properties, 'Grid 1').text(1) == '31.000 ms'
        panel.set_executions((), ())
        assert panel.selected_key is None and panel.tree.topLevelItemCount() == 0
        assert panel.inspector.properties.topLevelItemCount() == 0
    finally:
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)


def test_explorer_tabs_and_inspector_do_not_change_recognition_selection(app, isolate_window_project_root):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.array(Image.new('RGB', (32, 20))), None, 'test'))
        a, b = board(), board(offset=12)
        result = grids_result(a, b)
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
        window.pipeline.phase, window.pipeline.phase_id = object(), 2
        window.pipeline.cell, window.pipeline.cell_id = object(), 3
        window.recognition_controller.accept_result(result, selected_grid=result.grids[0])
        state = window.session.selection
        for grid, prediction in zip(result.grids, (a,b)):
            record = TraceRecorder()
            with record.span('Cell recognition API'):
                with record.span('Forward'):
                    pass
            value = replace(recognition(window.session.frame.image, result, grid, prediction),
                            execution_trace=record.snapshot())
            publish(state, value)
            job = grid.detection_index + 1
            window.live_performance.started(job, 'cell recognition', window.session.generation)
            window.record_recognition_result(job, 'cell', value)
        state.select_cell(0, 0)
        window.refresh_selection()
        selected, cell = state.selected, state.selected_cell
        recognition_inspector = window.inspector_controller.cell_inspector
        window.inspector_pages.setCurrentWidget(recognition_inspector)
        panel = window.performance_panel
        assert [window.explorer_tabs.tabText(i) for i in range(window.explorer_tabs.count())] == ['Recognition', 'Performance', 'History']
        window.inspection_tabs.setCurrentWidget(window.layers_panel)
        window.explorer_tabs.setCurrentWidget(panel.explorer)
        assert window.inspection_tabs.currentWidget() is window.layers_panel
        assert window.inspector_pages.currentWidget() is recognition_inspector
        item = panel.tree.topLevelItem(1)
        assert item.text(0) == 'Cell recognition · Unrecorded'
        panel.tree.setCurrentItem(item)
        panel.tree.itemClicked.emit(item, 0)
        assert panel.inspector.title.text() == 'Cell recognition · Unrecorded'
        assert window.inspection_tabs.currentWidget() is window.layers_panel
        tabs = window.inspector_pages
        assert [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)] == ['Performance', 'Image']
        tabs.setCurrentWidget(window.inspector_controller.image_inspector)
        window.refresh_selection()
        assert tabs.currentWidget() is window.inspector_controller.image_inspector
        panel.tree.itemClicked.emit(item, 0)
        assert tabs.currentWidget() is panel.inspector
        assert window.inspection_tabs.currentWidget() is window.layers_panel
        assert state.selected == selected and state.selected_cell == cell
        window.refresh_selection()
        assert panel.tree.currentItem() is item
        window.explorer_tabs.setCurrentIndex(0)
        assert window.inspector_pages.currentWidget() is panel.inspector
        window.result_tree.itemClicked.emit(window.result_tree.currentItem(), 0)
        assert window.inspector_pages.currentWidget() is recognition_inspector
        assert state.selected == selected and state.selected_cell == cell
        window.set_frame(Frame(np.array(Image.new('RGB', (20, 20))), None, 'new'))
        assert panel.tree.topLevelItemCount() == 0 and panel.selected_key is None
    finally:
        window.close()
        app.processEvents()


def test_measured_trace_tree_exposes_timestamps_and_thread(app):
    from recognition_lab.recognition.trace import TraceRecorder

    recorder = TraceRecorder()
    with recorder.span('Geometry API'):
        with recorder.span('Geometry model forward (host call)', inputs=5, passes=1, device='cpu'):
            pass
    trace = recorder.snapshot()
    panel = PerformancePanel()
    try:
        panel.set_executions((trace_node(trace),), (trace,))
        item = find(panel.tree, 'Geometry model forward (host call)')
        panel.tree.setCurrentItem(item)
        assert item.text(3) == '5' and item.text(4) == '1'
        props = panel.inspector.properties
        fields = {props.topLevelItem(i).text(0): props.topLevelItem(i).text(1)
                  for i in range(props.topLevelItemCount())}
        assert fields['Start offset'].endswith(' ms') and fields['End offset'].endswith(' ms')
        assert fields['Device'] == 'cpu' and fields['Thread ID'].isdigit()
        assert 'not GPU kernel time' in panel.inspector.description.text()
        key = panel.selected_key
        panel.set_executions((trace_node(trace),), (trace,))
        assert panel.selected_key == key and panel.tree.currentItem() is item
        panel.set_executions((), ())
        assert panel.selected_key is None and props.topLevelItemCount() == 0
    finally:
        delete_widget(panel.explorer)
        delete_widget(panel.inspector)
