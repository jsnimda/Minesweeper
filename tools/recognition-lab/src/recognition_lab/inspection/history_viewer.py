"""Separate read-only viewer context for illustrative history captures."""
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox

from .history_preview import CAPTURES, applicable, render


class HistoryViewer:
    def __init__(self, window):
        self.window = window
        self.capture = None
        self.saved = None
        self.mode = QComboBox()
        self.mode.addItems(['Raw capture', 'Composite image', 'Capture focus', 'Capture provenance'])
        self.mode.setToolTip('Illustrative historical image display')
        window.viewer_toolbar.insertWidget(window.viewer_toolbar.actions()[0], self.mode)
        self.mode.hide()
        self.mode.currentTextChanged.connect(self.draw)
        window.history_panel.capture_selected.connect(self.select)
        window.history_panel.live_requested.connect(self.return_to_live)

    @property
    def active(self):
        return self.capture is not None

    def select(self, identity):
        w = self.window
        if w.operations.active or w.capture_in_progress:
            w.history_panel.return_to_live()
            return
        if not self.active:
            self.saved = (w.canvas.source_image, w.canvas.transform, w.canvas.mode,
                          w.workspace.currentWidget(), w.canvas.visualization)
            w.content_mode.hide()
            self.mode.show()
            w.workspace.setCurrentWidget(w.viewer_container)
        self.capture = CAPTURES[identity]
        with QSignalBlocker(self.mode):
            self.mode.setCurrentText('Capture focus')
        self.draw()
        w.update_action_states()

    def draw(self, *args):
        if not self.active:
            return
        w = self.window
        capture = self.capture
        w.history_focus_opacity.setEnabled(self.mode.currentText() == 'Capture focus')
        old_size, old_transform, old_mode = w.canvas.image_size, w.canvas.transform, w.canvas.mode
        image = render(capture, self.mode.currentText(), opacity=w.history_focus_opacity.value(),
                       boundaries=w.history_boundaries.isChecked())
        w.canvas.set_image(image)
        if old_size == w.canvas.image_size and old_mode == 'manual':
            w.canvas.set_transform(old_transform)
        w.content_label.setText(f'HISTORICAL PREVIEW · {capture.id} · {self.mode.currentText()} · illustrative pixels')
        if self.mode.currentText() == 'Capture provenance':
            legend = ' · '.join(f'{c.id}: RGB {c.color}' for c in applicable(capture))
            w.legend_label.setText('Last contributing capture: ' + legend + ' · dark = base image')
            w.legend_label.show()
        else:
            w.legend_label.clear(); w.legend_label.hide()
        w.image_status.setText(f'Preview: {image.shape[1]} × {image.shape[0]}')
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
        image, transform, mode, workspace, visualization = self.saved
        self.capture = None
        self.saved = None
        self.mode.hide()
        w.content_mode.show()
        w.canvas.set_image(image)
        if mode == 'manual':
            w.canvas.set_transform(transform)
        w.canvas.set_visualization(visualization)
        w.workspace.setCurrentWidget(workspace)
        w.redraw()
        w.viewer_content.clear_cursor_status()
        w.update_action_states()
