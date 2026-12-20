import numpy as np
import pytest
import skia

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
        assert [group.title() for group in groups] == titles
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
