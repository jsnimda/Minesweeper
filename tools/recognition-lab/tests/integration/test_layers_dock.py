import numpy as np
import pytest
import skia

from PySide6.QtGui import QShortcutEvent
from PySide6.QtTest import QSignalSpy
from PySide6.QtWidgets import QCheckBox, QGroupBox, QScrollArea
from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from tests.support.cells import board, grids_result, publish, recognition


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_group_hierarchy_and_independent_controls(app):
    window = MainWindow()
    for checkbox in window.automatic_visualization.values():
        checkbox.setChecked(False)
    try:
        titles = ['Image', 'Automatic visualization', 'Detection', 'Geometry', 'Cell recognition', 'Solver',
                  'Recognition diagnostics', 'Annotation appearance', 'Vector appearance', 'Desktop overlay']
        scroll, = window.layers_panel.findChildren(QScrollArea)
        panel = scroll.widget()
        groups = [panel.layout().itemAt(i).widget() for i in range(panel.layout().count() - 1)]
        assert groups[2] is window.show_all_layers
        assert type(groups[2]) is QCheckBox and not groups[2].isTristate()
        assert groups[2].text() == 'Show all layers'
        assert [group.title() for group in groups if group is not window.show_all_layers] == titles
        groups.remove(window.show_all_layers)
        assert all(isinstance(group, QGroupBox) and not group.isCheckable() for group in groups)
        automatic = list(window.automatic_visualization.values())
        assert [check.text() for check in automatic] == titles[2:7]
        assert all(type(check) is QCheckBox and not check.isTristate() for check in automatic)
        assert len(panel.findChildren(QScrollArea)) == 0
        for group, controls in {
            'Image': [window.pixel_grid],
            'Automatic visualization': list(window.automatic_visualization.values()),
            'Detection': [window.layer_widgets[key] for key in
                          ('detections', 'detection_labels', 'numeric', 'inspection')],
            'Geometry': [window.layer_widgets['boundaries']],
            'Cell recognition': [window.cell_visible, window.cell_overlay, window.cell_opacity, window.cell_legend],
            'Solver': [window.solver_overlay, window.solver_probability_labels, window.solver_overlay_legend],
            'Recognition diagnostics': [window.layer_widgets[k] for k in ('crops', 'tiles', 'initial_tiles', 'retry_tiles')],
            'Annotation appearance': [window.annotation_opacity, window.annotation_overlap_opacity],
            'Vector appearance': [window.stroke_mode, window.stroke_width, window.vector_opacity],
            'Desktop overlay': [*window.overlay_layer_widgets.values(), window.opacity],
        }.items():
            assert all(window.layer_groups[group].isAncestorOf(widget) for widget in controls)
        detection_form = window.layer_groups['Detection'].layout()
        assert [detection_form.itemAt(i).widget().text() for i in range(detection_form.count())] == [
            'Bounding boxes', 'Detection labels', 'Numeric recognition', 'Inspection outlines',
        ]
        assert set(window.overlay_layer_widgets) == {'detections', 'numeric', 'crops', 'boundaries'}
        assert 'centers' not in window.visualization_state.widgets
        assert not hasattr(window, 'history_boundaries') and not hasattr(window, 'history_focus_opacity')
        assert isinstance(window.cell_overlay, WheelSafeComboBox)
        assert isinstance(window.stroke_width, WheelSafeDoubleSpinBox)
        assert isinstance(window.cell_opacity, WheelSafeSpinBox)
        state = window.visualization_state
        for key, checkbox in state.widgets.items():
            assert checkbox.isEnabled() and checkbox.toolTip()
            requested = checkbox.isChecked()
            checkbox.click()
            assert checkbox.isChecked() is not requested
            assert not state.effective(key)
            checkbox.click()
        window.layer_widgets['numeric'].setChecked(False)
        assert window.overlay_layer_widgets['numeric'].isChecked()
        window.overlay_layer_widgets['detections'].setChecked(False)
        assert window.layer_widgets['detections'].isChecked()
        window.solver_overlay.click()
        assert window.solver_probability_labels.isEnabled()
        window.solver_probability_labels.click()
        assert window.solver_probability_labels.isChecked()
        window.stroke_mode.setCurrentIndex(1)
        assert window.stroke_width.isEnabled()
        assert (window.stroke_width.value(), window.stroke_width.suffix()) == (2, ' source px')
        window.stroke_mode.setCurrentIndex(0)
        assert (window.stroke_width.value(), window.stroke_width.suffix()) == (1, ' physical px')
        window.layer_widgets['tiles'].setChecked(True)
        assert window.layers()['tiles'] and not window.layers()['crops']
    finally:
        window.close(); app.processEvents()


def test_cell_settings_persist_independently_when_unavailable(app):
    first = MainWindow()
    for checkbox in first.automatic_visualization.values():
        checkbox.setChecked(False)
    try:
        assert not first.cell_visible.isChecked()
        assert first.cell_overlay.currentText() == 'Predicted states'
        assert [first.cell_overlay.itemText(i) for i in range(first.cell_overlay.count())] == ['Predicted states', 'Confidence']
        assert first.cell_visible.isEnabled() and first.cell_overlay.isEnabled() and first.cell_opacity.isEnabled()
        first.cell_overlay.setCurrentText('Confidence')
        assert not first.cell_visible.isChecked()
        first.cell_opacity.setValue(42)
        first.cell_visible.click()
        first.cell_visible.click()
        assert first.cell_overlay.currentText() == 'Confidence' and first.cell_opacity.value() == 42
        first.app_settings.sync()
    finally:
        first.close(); app.processEvents()
    second = MainWindow()
    try:
        assert not second.cell_visible.isChecked() and second.cell_overlay.currentText() == 'Confidence'
        assert second.cell_opacity.value() == 42
        second.cell_visible.click()
        second.app_settings.sync()
    finally:
        second.close(); app.processEvents()
    third = MainWindow()
    try:
        assert third.cell_visible.isChecked() and third.cell_overlay.currentText() == 'Confidence'
        assert third.cell_visible.isEnabled() and third.cell_opacity.value() == 42
        assert not third.visualization_state.effective('cell')
    finally:
        third.close(); app.processEvents()


def test_annotation_appearance_persists_independently_of_automatic_visualization(app):
    first = MainWindow()
    try:
        for control, value in ((first.annotation_opacity, 100), (first.annotation_overlap_opacity, 60)):
            assert isinstance(control, WheelSafeSpinBox)
            assert (control.minimum(), control.maximum(), control.value(), control.suffix()) == (0, 100, value, '%')
        first.annotation_opacity.setValue(37)
        for checkbox in first.automatic_visualization.values():
            checkbox.setChecked(False)
        first.annotation_overlap_opacity.setValue(12)
        first.vector_opacity.setValue(22)
        first.app_settings.sync()
    finally:
        first.close(); app.processEvents()

    second = MainWindow()
    try:
        assert second.vector_opacity.value() == 100
        for enabled in (True, False):
            for checkbox in second.automatic_visualization.values():
                checkbox.setChecked(enabled)
            assert (second.annotation_opacity.value(), second.annotation_overlap_opacity.value()) == (37, 12)
    finally:
        second.close(); app.processEvents()


def test_cell_visibility_changes_rendering_without_resetting_mode_or_opacity(app):
    window = MainWindow()
    for checkbox in window.automatic_visualization.values():
        checkbox.setChecked(False)
    try:
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
        window.pipeline.phase, window.pipeline.phase_id = object(), 2
        window.pipeline.cell, window.pipeline.cell_id = object(), 3
        prediction = board()
        result = grids_result(prediction)
        window.recognition_controller.accept_result(result)
        window.vector_opacity.setValue(0)
        window.annotation_opacity.setValue(0)
        window.redraw()
        assert window.cell_visible.isEnabled() and not window.cell_visible.isChecked()
        def render():
            surface = skia.Surface(32, 20); canvas = surface.getCanvas(); canvas.clear(0xffffffff)
            window.canvas.visualization(canvas, 1, 1)
            return surface.makeImageSnapshot().toarray().copy()
        hidden = render()
        window.cell_overlay.setCurrentText('Confidence')
        assert not window.cell_visible.isChecked()
        assert np.array_equal(hidden, render())
        window.cell_opacity.setValue(73)
        window.cell_visible.click()
        assert not window.visualization_state.effective('cell')
        assert np.array_equal(hidden, render())
        publish(window.session.selection, recognition(window.session.frame.image, result, result.grids[0], prediction))
        window.redraw()
        assert window.visualization_state.effective('cell')
        confidence = render()
        assert not np.array_equal(hidden, confidence)
        automatic = window.automatic_visualization['Cell recognition']
        automatic.setChecked(True)
        assert np.array_equal(confidence, render())
        automatic.setChecked(False)
        assert window.cell_visible.isChecked() and np.array_equal(confidence, render())
        window.cell_visible.setChecked(False)
        assert np.array_equal(hidden, render())
        assert window.cell_overlay.currentText() == 'Confidence' and window.cell_opacity.value() == 73
        window.cell_visible.setChecked(True)
        assert np.array_equal(confidence, render())
        window.cell_overlay.setCurrentText('Predicted states')
        assert not np.array_equal(confidence, render())
        window.recognition_controller.invalidate_cells()
        assert window.cell_visible.isEnabled() and window.cell_visible.isChecked()
        assert not window.visualization_state.effective('cell')
        assert window.cell_overlay.currentText() == 'Predicted states' and window.cell_opacity.value() == 73
    finally:
        window.close(); app.processEvents()


def test_show_all_layers_changes_only_requested_visibility(app, monkeypatch):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        result = grids_result(board(), board(offset=12))
        window.recognition_controller.accept_result(result)
        selection = window.session.selection
        identity = selection.snapshot.geometry_id(0)
        selection.select(identity)
        window.refresh_snapshot()
        window.automatic_visualization['Geometry'].setChecked(False)
        window.pixel_grid.setChecked(True)
        window.cell_overlay.setCurrentText('Confidence')
        window.cell_opacity.setValue(42)
        window.annotation_opacity.setValue(72)
        window.overlay_layer_widgets['numeric'].setChecked(False)

        def independent_values():
            return (window.pixel_grid.isChecked(), window.cell_overlay.currentText(),
                    window.cell_opacity.value(), window.annotation_opacity.value(),
                    [check.isChecked() for check in window.automatic_visualization.values()],
                    [check.isChecked() for check in window.overlay_layer_widgets.values()])

        master = window.show_all_layers
        checks = [*window.layer_widgets.values(), window.cell_visible, window.solver_overlay,
                  window.solver_probability_labels]
        scope = window.visualization_state.scope
        availability = window.visualization_state.availability.copy()
        transform = window.canvas.transform
        independent = independent_values()
        keys = set(window.app_settings.allKeys())
        refreshes = []
        update = window.viewer_content.update

        def record_update():
            refreshes.append(True)
            update()

        monkeypatch.setattr(window.viewer_content, 'update', record_update)
        assert not master.isChecked()
        master.click()
        assert master.isChecked() and all(check.isChecked() for check in checks)
        assert window.actions['grid'].isChecked()
        assert len(refreshes) == 1
        assert window.visualization_state.scope is scope and scope.grids == {0}
        assert window.visualization_state.availability == availability
        assert not window.visualization_state.effective('cell')
        assert not window.visualization_state.effective('solver')
        assert selection.selected == identity and window.session.result is result
        assert window.canvas.transform == transform
        assert window.app_settings.value('layers/cell_visible', type=bool)

        master.click()
        assert not master.isChecked() and not any(check.isChecked() for check in checks)
        assert not window.actions['grid'].isChecked()
        assert len(refreshes) == 2
        assert independent_values() == independent
        assert set(window.app_settings.allKeys()) - keys <= {'layers/cell_visible'}
        assert not window.app_settings.value('layers/cell_visible', type=bool)

        with monkeypatch.context() as history:
            history.setattr(window.history_viewer, 'record', object())
            history.setattr(window.history_viewer, 'draw', lambda: pytest.fail('History was redrawn'))
            master.click()
            assert master.isChecked() and window.actions['grid'].isChecked()
            assert window.canvas.transform == transform
    finally:
        window.close(); app.processEvents()


def test_show_all_layers_tracks_individual_action_shortcut_and_selection_changes(app):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        window.recognition_controller.accept_result(grids_result(board(), board(offset=12)))
        master = window.show_all_layers
        master.click()
        spy = QSignalSpy(master.toggled)
        window.solver_probability_labels.click()
        assert not master.isChecked() and window.cell_visible.isChecked()
        window.solver_probability_labels.click()
        assert master.isChecked()

        action = window.actions['grid']
        action.trigger()
        assert not master.isChecked() and window.cell_visible.isChecked()
        assert action.shortcut().toString() == 'G'
        app.sendEvent(action, QShortcutEvent(action.shortcut(), 0))
        assert action.isChecked() and master.isChecked()

        window.automatic_visualization['Solver'].setChecked(False)
        window.result_tree.setCurrentItem(None)
        assert not master.isChecked()
        assert window.solver_overlay.isChecked() and window.solver_probability_labels.isChecked()
        assert not window.cell_visible.isChecked()
        assert window.layer_widgets['boundaries'].isChecked()
        assert spy.count() == 0
    finally:
        window.close(); app.processEvents()
