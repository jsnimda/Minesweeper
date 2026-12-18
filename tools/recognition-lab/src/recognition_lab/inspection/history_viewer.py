"""Read-only historical presentation, independent of the live session."""
import skia
from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import QCheckBox, QComboBox

from ..viewer.solver_visualization import probability_color
from .history_preview import CAPTURES, META, RECOGNITION_FOR, applicable, base_image, board_image, render


class HistoryViewer:
    def __init__(self, window):
        self.window = window
        self.record = None
        self.capture = None
        self.saved = None
        self.mode = QComboBox()
        self.mode.addItems(['Raw capture', 'Composite image', 'Capture focus', 'Capture provenance', 'Recognized board'])
        self.mode.setToolTip('Illustrative historical image display')
        window.viewer_toolbar.insertWidget(window.viewer_toolbar.actions()[0], self.mode)
        self.mode.hide()
        self.overlay = QCheckBox('Preview solver overlay')
        self.overlay.setChecked(True)
        window.viewer_toolbar.insertWidget(window.viewer_toolbar.actions()[1], self.overlay)
        self.overlay.hide()
        self.mode.currentTextChanged.connect(self.draw)
        self.overlay.toggled.connect(self.draw)
        window.history_panel.record_selected.connect(self.select)
        window.history_panel.live_requested.connect(self.return_to_live)
        window.history_inspector.navigate.connect(window.history_panel.select_record)
        window.explorer_tabs.currentChanged.connect(self._keep_inspector)

    @property
    def active(self):
        return self.record is not None

    def _keep_inspector(self, *args):
        if self.active:
            self.window.inspector_pages.setCurrentWidget(self.window.history_inspector)

    def select(self, identity):
        w = self.window
        if w.operations.active or w.capture_in_progress:
            w.history_panel.return_to_live()
            return
        if not self.active:
            self.saved = (w.canvas.source_image, w.canvas.transform, w.canvas.mode,
                          w.workspace.currentWidget(), w.canvas.visualization,
                          w.inspector_pages.currentWidget())
            w.content_mode.hide()
            self.mode.show(); self.overlay.show()
            w.workspace.setCurrentWidget(w.viewer_container)
        item = w.history_panel.items[identity]
        self.record = item.data(0, Qt.ItemDataRole.UserRole + 2)  # Qt.UserRole + 2: structured record
        meta = META[identity]
        self.capture = CAPTURES.get(meta.image)
        execution = iteration = None
        parent = item.parent()
        while parent is not None:
            record = parent.data(0, Qt.ItemDataRole.UserRole + 2)
            if record.kind in ('Recognition', 'Gameplay'):
                execution = record.id
            elif record.kind == 'iteration':
                iteration = record.id
            parent = parent.parent()
        w.history_inspector.set_record(self.record, execution, iteration)
        w.inspector_pages.setCurrentWidget(w.history_inspector)
        with QSignalBlocker(self.mode):
            self.mode.setCurrentText('Capture focus' if self.record.id in CAPTURES else 'Composite image')
        self.draw()
        w.update_action_states()

    def update_solver(self):
        w = self.window
        meta = META[self.record.id]
        dashboard = w.solver_dashboard
        values = {key: 'Unavailable' for key in dashboard.fields}
        if meta.solver:
            values.update(grid='5 × 7', counts='1 safe · 1 mine · 1 unresolved', risk='0%',
                          method='Local probability', completion='Complete', consistency='Consistent',
                          next_step='Unavailable', guess='20% at (0, 6)', readiness='Historical preview · read-only',
                          duration='130 ms' if meta.solver == 'O-012' else '200 ms', nodes='42', search_calls='3')
            dashboard.status.setText(f'HISTORICAL PREVIEW · {meta.solver} · illustrative analysis')
        else:
            dashboard.status.setText('HISTORICAL PREVIEW · solver analysis unavailable for this record')
        for key, value in values.items():
            dashboard.fields[key].setText(value)

    def draw(self, *args):
        if not self.active:
            return
        w = self.window
        meta = META[self.record.id]
        capture = self.capture
        mode = self.mode.currentText()
        w.history_focus_opacity.setEnabled(capture is not None and mode == 'Capture focus')
        w.history_boundaries.setEnabled(capture is not None)
        old_size, old_transform, old_mode = w.canvas.image_size, w.canvas.transform, w.canvas.mode
        if meta.image is None:
            image = None
        elif capture is None and mode in ('Raw capture', 'Capture focus', 'Capture provenance'):
            image = None
        elif mode == 'Recognized board' and self.record.id not in RECOGNITION_FOR:
            image = None
        elif mode == 'Recognized board':
            image = board_image(revealed=0 if capture is None or capture.id == 'O-013' else 2 if capture.id == 'O-022' else 1)
        elif capture is not None:
            image = render(capture, mode, opacity=w.history_focus_opacity.value(), boundaries=w.history_boundaries.isChecked())
        else:
            image = base_image()
        w.canvas.set_image(image)
        if image is not None and old_size == w.canvas.image_size and old_mode == 'manual':
            w.canvas.set_transform(old_transform)
        overlay_available = bool(meta.solver and image is not None and mode in ('Recognized board', 'Composite image', 'Capture focus'))
        self.overlay.setEnabled(overlay_available)
        if overlay_available and self.overlay.isChecked():
            def draw_overlay(canvas, magnification, dpr):
                for (row, col), probability in (((0, 3), 0), ((3, 5), 1), ((0, 6), .2)):
                    rect = skia.Rect.MakeXYWH(col * 16, row * 16, 16, 16)
                    canvas.drawRect(rect, skia.Paint(Color=probability_color(probability)))
            w.canvas.set_visualization(draw_overlay)
        label = f'HISTORICAL PREVIEW · {self.record.id} · {mode} · illustrative'
        unavailable = ('Recognition unavailable' if mode == 'Recognized board' and meta.image else
                       'Regional capture unavailable' if meta.image and capture is None and mode in ('Raw capture', 'Capture focus', 'Capture provenance') else 'Image unavailable')
        w.content_label.setText(label if image is not None else f'{label} · {unavailable}')
        if mode == 'Capture provenance' and capture is not None:
            legend = ' · '.join(f'{c.id}: RGB {c.color}' for c in applicable(capture))
            w.legend_label.setText('Last contributing capture: ' + legend + ' · dark = base image')
            w.legend_label.show()
        elif overlay_available and self.overlay.isChecked():
            w.legend_label.setText('Illustrative solver: green safe · red mine · yellow/orange probability')
            w.legend_label.show()
        else:
            w.legend_label.clear(); w.legend_label.hide()
        w.image_status.setText(f'Preview: {image.shape[1]} × {image.shape[0]}' if image is not None else 'Preview: image unavailable')
        w.image_status.setToolTip('Synthetic preview image; no desktop mapping')
        w.viewer_content.clear_cursor_status()

    def cursor(self, inspection):
        w = self.window
        if not self.active:
            w.viewer_content.update_cursor_status(inspection)
            return
        w.cursor_status.setText(f'Preview pixels: {inspection.x:.3f}, {inspection.y:.3f} | Pixel: {inspection.pixel}')
        w.cursor_status.setToolTip('Synthetic image coordinates; no desktop mapping')

    def return_to_live(self):
        if not self.active:
            return
        w = self.window
        image, transform, mode, workspace, visualization, inspector = self.saved
        self.record = self.capture = None
        self.saved = None
        self.mode.hide(); self.overlay.hide()
        w.content_mode.show()
        w.canvas.set_image(image)
        if mode == 'manual':
            w.canvas.set_transform(transform)
        w.canvas.set_visualization(visualization)
        w.workspace.setCurrentWidget(workspace)
        w.inspector_pages.setCurrentWidget(inspector)
        w.redraw()
        w.viewer_content.clear_cursor_status()
        w.update_action_states()
