import numpy as np
import pytest
import skia

from PySide6.QtCore import Qt
from PySide6.QtGui import QShortcutEvent
from PySide6.QtWidgets import QCheckBox, QDialogButtonBox, QGroupBox, QScrollArea
from recognition_lab.app.main_window import MainWindow
from recognition_lab.capture.frame import Frame
from recognition_lab.viewer.cell_visualization import CONFIDENCE_LEGEND, STATE_LEGEND
from recognition_lab.wheel_safe import WheelSafeComboBox, WheelSafeDoubleSpinBox, WheelSafeSpinBox
from tests.support.cells import board, grids_result, publish, recognition


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_group_hierarchy_and_independent_controls(app):
    window = MainWindow()
    try:
        titles = ['Image', 'Detection', 'Geometry', 'Cell recognition', 'Solver', 'Constraint components',
                  'Recognition diagnostics', 'Annotation appearance', 'Vector appearance', 'Desktop overlay']
        scroll, = window.layers_panel.findChildren(QScrollArea)
        panel = scroll.widget()
        groups = [panel.layout().itemAt(i).widget() for i in range(panel.layout().count() - 1)]
        buttons = groups.pop()
        assert buttons.button(QDialogButtonBox.StandardButton.RestoreDefaults) is window.restore_layers_button
        assert type(window.show_overlays) is QCheckBox and not window.show_overlays.isTristate()
        assert window.show_overlays.text() == 'Show overlays'
        assert [group.title() for group in groups] == titles
        assert all(isinstance(group, QGroupBox) and group.isCheckable() == (group.title() == 'Constraint components') for group in groups)
        assert len(panel.findChildren(QScrollArea)) == 0
        for group, controls in {
            'Image': [window.show_overlays, window.pixel_grid],
            'Detection': [window.layer_widgets[key] for key in
                          ('detections', 'detection_labels', 'numeric')],
            'Geometry': [window.layer_widgets[key] for key in ('boundaries', 'centers')],
            'Cell recognition': [window.cell_visible, window.cell_overlay, window.cell_opacity, window.cell_legend],
            'Solver': [window.solver_overlay, window.solver_probability_labels, window.solver_overlay_legend],
            'Recognition diagnostics': [window.layer_widgets[k] for k in ('crops', 'tiles', 'initial_tiles', 'retry_tiles')],
            'Annotation appearance': [window.annotation_opacity, window.annotation_overlap_opacity],
            'Vector appearance': [window.stroke_mode, window.stroke_width, window.vector_opacity],
            'Desktop overlay': [*window.overlay_layer_widgets.values(), window.opacity],
        }.items():
            assert all(window.layer_groups[group].isAncestorOf(widget) for widget in controls)
        image_form = window.layer_groups['Image'].layout()
        assert [image_form.itemAt(i).widget() for i in range(image_form.count())] == [
            window.show_overlays, window.pixel_grid,
        ]
        assert window.show_overlays.isChecked()
        assert not window.pixel_grid.isChecked() and not window.solver_probability_labels.isChecked()
        assert {key for key, check in window.visualization_state.widgets.items() if check.isChecked()} == {
            'detections', 'detection_labels', 'numeric', 'boundaries', 'solver',
        }
        detection_form = window.layer_groups['Detection'].layout()
        assert [detection_form.itemAt(i).widget().text() for i in range(detection_form.count())] == [
            'Bounding boxes', 'Detection labels', 'Numeric recognition',
        ]
        assert set(window.overlay_layer_widgets) == {'detections', 'numeric', 'crops', 'boundaries'}
        assert window.layer_widgets['centers'].text() == 'Cell centers'
        assert 'diagonals' not in window.visualization_state.widgets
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


def test_narrow_layers_dock_can_scroll_to_controls(app):
    window = MainWindow()
    try:
        window.inspection_tabs.setCurrentWidget(window.layers_panel)
        window.show()
        scroll, = window.layers_panel.findChildren(QScrollArea)
        for width in (220, 650, 220):
            window.resizeDocks([window.inspection_dock], [width], Qt.Orientation.Horizontal)
            app.processEvents()
            assert abs(window.inspection_dock.width() - width) <= 2
            horizontal = scroll.horizontalScrollBar()
            if scroll.widget().width() > scroll.viewport().width():
                assert horizontal.maximum() > 0 and horizontal.isVisible()
                horizontal.setValue(horizontal.maximum())
                assert scroll.widget().geometry().right() == scroll.viewport().rect().right()
            assert scroll.verticalScrollBar().isVisible()
            for widget in (window.cell_legend, window.solver_overlay_legend,
                           window.restore_layers_button, window.opacity):
                scroll.ensureWidgetVisible(widget)
                app.processEvents()
                assert not widget.visibleRegion().isEmpty()
    finally:
        window.close(); app.processEvents()


@pytest.mark.parametrize(('attribute', 'long_text', 'alternate_text'), [
    ('cell_legend', STATE_LEGEND, CONFIDENCE_LEGEND),
    ('solver_overlay_legend',
     'Local mine probability: green safe; yellow to orange to red indicates increasing risk. '
     'Unknown cells are uncolored; yellow outline: lowest known risk. Conditional on recognition. '
     'Recognition data carried forward from a previous frame.',
     'Green: solver-proven safe cells; red: proven mines. Yellow outline: lowest known risk. '
     'Conditional on recognition.'),
])
def test_layer_legend_reflows_on_text_and_dock_width_changes(app, attribute, long_text, alternate_text):
    window = MainWindow()
    try:
        window.inspection_tabs.setCurrentWidget(window.layers_panel)
        window.show()
        legend = getattr(window, attribute)
        short_text = legend.text()

        def fitted_size():
            # The form posts layout requests to the panel, then the scroll area.
            for _ in range(3):
                app.processEvents()
            assert legend.height() >= legend.heightForWidth(legend.width()), legend.text()
            assert legend.parentWidget().contentsRect().contains(legend.geometry())
            return legend.width(), legend.height()

        def resize(width):
            window.resizeDocks([window.inspection_dock], [width], Qt.Orientation.Horizontal)

        resize(650)
        short_size = fitted_size()
        legend.setText(long_text)
        wide_size = fitted_size()
        assert wide_size[1] > short_size[1]

        resize(350)
        narrow_size = fitted_size()
        assert narrow_size[0] < wide_size[0]
        assert narrow_size[1] > wide_size[1]

        legend.setText(alternate_text)
        fitted_size()
        legend.setText(short_text)
        assert fitted_size()[1] < narrow_size[1]
        legend.setText(long_text)
        assert fitted_size() == narrow_size

        resize(220)
        assert fitted_size()[0] < narrow_size[0]
        legend.setText(short_text)
        fitted_size()
        legend.setText(long_text)
        fitted_size()

        resize(650)
        assert fitted_size() == wide_size
    finally:
        window.close(); app.processEvents()


def test_cell_settings_persist_independently_when_unavailable(app):
    first = MainWindow()
    try:
        assert not first.cell_visible.isChecked()
        assert first.cell_overlay.currentText() == 'Predicted states'
        assert [first.cell_overlay.itemText(i) for i in range(first.cell_overlay.count())] == ['Predicted states', 'Confidence']
        assert first.cell_visible.isEnabled() and first.cell_overlay.isEnabled() and first.cell_opacity.isEnabled()
        first.cell_overlay.setCurrentText('Confidence')
        assert not first.cell_visible.isChecked()
        first.cell_opacity.setValue(42)
        first.show_overlays.click()
        assert not first.cell_visible.isChecked() and not first.show_overlays.isChecked()
        assert first.cell_overlay.currentText() == 'Confidence' and first.cell_opacity.value() == 42
        assert not first.app_settings.contains('layers/cell_visible')
        first.app_settings.setValue('layers/cell_visible', True)
        first.app_settings.setValue('layers/automatic/solver', False)
        first.app_settings.sync()
    finally:
        first.close(); app.processEvents()
    second = MainWindow()
    try:
        assert not second.cell_visible.isChecked() and second.cell_overlay.currentText() == 'Confidence'
        assert second.cell_opacity.value() == 42
        assert second.show_overlays.isChecked()
        assert not second.solver_probability_labels.isChecked()
        assert not second.layer_widgets['tiles'].isChecked()
        assert not second.app_settings.contains('layers/cell_visible')
        assert not second.app_settings.contains('layers/automatic/solver')
        assert second.solver_overlay.isChecked()
    finally:
        second.close(); app.processEvents()


    first = MainWindow()
    try:
        for control, value in ((first.annotation_opacity, 100), (first.annotation_overlap_opacity, 60)):
            assert isinstance(control, WheelSafeSpinBox)
            assert (control.minimum(), control.maximum(), control.value(), control.suffix()) == (0, 100, value, '%')
        first.annotation_opacity.setValue(37)
        first.annotation_overlap_opacity.setValue(12)
        first.vector_opacity.setValue(22)
        first.app_settings.sync()
    finally:
        first.close(); app.processEvents()

    second = MainWindow()
    try:
        assert second.vector_opacity.value() == 22
        for enabled in (True, False):
            second.show_overlays.setChecked(enabled)
            assert (second.annotation_opacity.value(), second.annotation_overlap_opacity.value()) == (37, 12)
    finally:
        second.close(); app.processEvents()


def test_cell_visibility_changes_rendering_without_resetting_mode_or_opacity(app):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 1
        window.pipeline.phase, window.pipeline.phase_id = object(), 2
        window.pipeline.cell, window.pipeline.cell_id = object(), 3
        prediction = board()
        result = grids_result(prediction)
        window.recognition_controller.accept_result(result)
        window.layer_widgets['detections'].setChecked(False)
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
        assert np.array_equal(confidence, render())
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


def test_show_overlays_hides_paint_and_preserves_hit_testing(app):
    window = MainWindow()
    try:
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        result = grids_result(board(), board(offset=12))
        window.recognition_controller.accept_result(result)
        selection = window.session.selection
        selection.select(selection.snapshot.detection_id(0))
        window.refresh_snapshot()
        window.show()
        window.canvas.minimap.set_enabled(False)
        window.canvas.zoom_by(12 / window.canvas.transform.scale)
        window.pixel_grid.setChecked(True)
        window.overlay_layer_widgets['numeric'].setChecked(False)
        transform = window.canvas.transform
        scope = window.visualization_state.scope
        identity = selection.selected
        checks = [*window.visualization_state.widgets.values(), window.solver_probability_labels,
                  window.pixel_grid, *window.overlay_layer_widgets.values()]
        before = [check.isChecked() for check in checks]
        shown = window.canvas.grab().toImage()
        annotation = window.canvas._painted_annotations[0]
        x0, y0, x1, y1 = annotation.bounds
        point = transform.to_viewport((x0 + x1) / 2, (y0 + y1) / 2)
        hit = window.canvas.annotation_at(selection.snapshot, point)
        assert hit is not None

        window.show_overlays.click()
        hidden = window.canvas.grab().toImage()
        assert hidden != shown
        assert window.canvas.annotation_at(selection.snapshot, point) == hit
        assert [check.isChecked() for check in checks] == before
        assert window.canvas.transform == transform and window.visualization_state.scope is scope
        assert selection.selected == identity and window.session.result is result

        action = window.actions['show_overlays']
        assert not action.isChecked()
        assert action.shortcut().toString() == 'G'
        app.sendEvent(action, QShortcutEvent(action.shortcut(), 0))
        assert window.show_overlays.isChecked() and action.isChecked()
        assert window.canvas.grab().toImage() == shown
        assert [check.isChecked() for check in checks] == before
    finally:
        window.close(); app.processEvents()


def test_restore_defaults_enabled_only_for_changed_viewer_controls(app):
    window = MainWindow()
    try:
        button = window.restore_layers_button
        assert not button.isEnabled()

        window.overlay_layer_widgets['numeric'].click()
        window.opacity.setValue(.5)
        assert not button.isEnabled()

        for control in (window.show_overlays, window.pixel_grid,
                        *window.layer_widgets.values(), window.cell_visible, window.solver_overlay,
                        window.solver_probability_labels):
            control.click()
            assert button.isEnabled(), control.text()
            control.click()
            assert not button.isEnabled(), control.text()

        for control in (window.cell_overlay, window.stroke_mode):
            control.setCurrentIndex(1)
            assert button.isEnabled()
            control.setCurrentIndex(0)
            assert not button.isEnabled()

        for control in (window.cell_opacity, window.annotation_opacity, window.annotation_overlap_opacity,
                        window.stroke_width, window.vector_opacity):
            default = control.value()
            control.setValue(default - control.singleStep())
            assert button.isEnabled()
            control.setValue(default)
            assert not button.isEnabled()

        action = window.actions['show_overlays']
        action.trigger()
        assert button.isEnabled()
        window.toolbar_pixel_grid.trigger()
        app.sendEvent(action, QShortcutEvent(action.shortcut(), 0))
        assert window.show_overlays.isChecked() and button.isEnabled()
        window.toolbar_pixel_grid.trigger()
        assert not button.isEnabled()
    finally:
        window.close(); app.processEvents()


def test_restore_layer_defaults_persists_and_preserves_live_context(app, monkeypatch):
    first = MainWindow()
    try:
        first.pixel_grid.setChecked(True)
        first.cell_overlay.setCurrentText('Confidence')
        first.cell_opacity.setValue(42)
        first.annotation_opacity.setValue(25)
        first.annotation_overlap_opacity.setValue(31)
        first.stroke_mode.setCurrentIndex(1)
        first.stroke_width.setValue(4)
        first.vector_opacity.setValue(22)
        first.app_settings.setValue('preferences/tooltips', False)
        first.app_settings.sync()
    finally:
        first.close(); app.processEvents()

    window = MainWindow()
    try:
        assert window.restore_layers_button.isEnabled()
        assert window.pixel_grid.isChecked() and window.toolbar_pixel_grid.isChecked()
        assert window.canvas.pixel_grid_visible
        assert window.stroke_mode.currentData() == 'image'
        assert (window.stroke_width.value(), window.stroke_width.suffix()) == (4, ' source px')
        window.set_frame(Frame(np.zeros((32, 20, 3), dtype=np.uint8), None, 'test'))
        result = grids_result(board(), board(offset=12))
        window.recognition_controller.accept_result(result)
        selection = window.session.selection
        identity = selection.snapshot.geometry_id(0)
        selection.select(identity)
        window.refresh_snapshot()
        assert window.visualization_state.scope.grids == {0}
        window.show_overlays.click()
        window.layer_widgets['centers'].setChecked(True)
        window.solver_overlay.setChecked(False)
        window.solver_probability_labels.setChecked(True)
        window.layer_widgets['boundaries'].setChecked(False)
        assert not window.actions['show_overlays'].isChecked()
        window.overlay_layer_widgets['numeric'].setChecked(False)
        window.opacity.setValue(.5)
        transform = window.canvas.transform
        scope = window.visualization_state.scope
        content = window.viewer_content.kind
        refreshes = []
        update = window.viewer_content.update

        def record_update(**kwargs):
            refreshes.append(True)
            update(**kwargs)

        monkeypatch.setattr(window.viewer_content, 'update', record_update)
        window.restore_layers_button.click()
        assert not window.restore_layers_button.isEnabled()
        assert not window.layer_widgets['centers'].isChecked()
        assert refreshes == [True]
        assert {key for key, check in window.visualization_state.widgets.items() if check.isChecked()} == {
            'detections', 'detection_labels', 'numeric', 'boundaries', 'solver',
        }
        assert not window.solver_probability_labels.isChecked()
        assert window.show_overlays.isChecked() and window.actions['show_overlays'].isChecked()
        assert not window.pixel_grid.isChecked() and not window.toolbar_pixel_grid.isChecked()
        assert not window.canvas.pixel_grid_visible
        assert window.cell_overlay.currentText() == 'Predicted states' and window.cell_opacity.value() == 65
        assert (window.annotation_opacity.value(), window.annotation_overlap_opacity.value()) == (100, 60)
        assert window.stroke_mode.currentData() == 'screen' and window.vector_opacity.value() == 100
        assert (window.stroke_width.value(), window.stroke_width.suffix()) == (1, ' physical px')
        assert not window.overlay_layer_widgets['numeric'].isChecked() and window.opacity.value() == .5
        assert selection.selected == identity and window.session.result is result
        assert window.visualization_state.scope is scope and window.canvas.transform == transform
        assert window.viewer_content.kind == content
        assert not window.app_settings.value('preferences/tooltips', type=bool)
    finally:
        window.close(); app.processEvents()

    reopened = MainWindow()
    try:
        assert not reopened.restore_layers_button.isEnabled()
        assert not reopened.pixel_grid.isChecked() and not reopened.toolbar_pixel_grid.isChecked()
        assert reopened.cell_overlay.currentText() == 'Predicted states' and reopened.cell_opacity.value() == 65
        assert (reopened.annotation_opacity.value(), reopened.annotation_overlap_opacity.value()) == (100, 60)
        assert reopened.stroke_mode.currentData() == 'screen' and reopened.vector_opacity.value() == 100
        assert reopened.stroke_width.value() == 1
        assert not reopened.app_settings.value('preferences/tooltips', type=bool)
    finally:
        reopened.close(); app.processEvents()


def test_restore_layer_defaults_leaves_history_view_intact(app, monkeypatch):
    window = MainWindow()
    try:
        window.pixel_grid.setChecked(True)
        window.show_overlays.click()
        window.history_viewer.record = object()
        transform = window.canvas.transform
        monkeypatch.setattr(window.history_viewer, '_apply_result',
                            lambda *args: pytest.fail('Historical result was reapplied'))
        window.restore_layers_button.click()
        assert window.canvas.transform == transform and not window.canvas.pixel_grid_visible
        assert window.show_overlays.isChecked() and window.actions['show_overlays'].isChecked()
        assert not window.toolbar_pixel_grid.isChecked()
        window.history_viewer.record = None
        window.redraw()
        assert not window.canvas.pixel_grid_visible
    finally:
        window.close(); app.processEvents()


def test_individual_layer_changes_leave_historical_canvas_intact(app):
    window = MainWindow()
    try:
        window.history_viewer.record = object()
        window.canvas.set_image(np.zeros((32, 20, 3), dtype=np.uint8))
        window.canvas.actual_size()
        transform = window.canvas.transform
        source = window.canvas.source_image
        window.actions['show_overlays'].trigger()
        assert not window.actions['show_overlays'].isChecked() and window.layer_widgets['boundaries'].isChecked()
        window.cell_visible.click()
        window.layer_widgets['detections'].click()
        window.cell_overlay.setCurrentText('Confidence')
        assert window.canvas.source_image is source
        assert window.canvas.mode == 'manual' and window.canvas.transform == transform
    finally:
        window.close(); app.processEvents()
