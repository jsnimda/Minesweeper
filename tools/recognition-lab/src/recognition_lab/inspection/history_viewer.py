"""Read-only viewing of images and results explicitly associated with a record."""
from PySide6.QtCore import QSignalBlocker
from PySide6.QtWidgets import QComboBox
from ..viewer.viewport import reanchor_viewport
from .history_inspector import artifacts


class HistoryViewer:
    def __init__(self, window):
        self.window = window
        self.record = self.saved = None
        self._images = []
        self.mode = QComboBox()
        self.mode.setToolTip('Recorded images associated with the selected record')
        self.mode_action = window.viewer_toolbar.insertWidget(window.actions['geometry_viewer'], self.mode)
        self.mode_action.setVisible(False)
        self.mode.currentIndexChanged.connect(self.draw)
        window.history_panel.can_inspect = self.can_inspect
        window.history_panel.record_selected.connect(self.select)
        window.history_panel.live_requested.connect(self.return_to_live)
        window.history_inspector.navigate.connect(window.history_panel.select_record)

    @property
    def active(self): return self.record is not None

    def can_inspect(self):
        w = self.window
        return not (w.operations.active or w.capture_in_progress or w.gameplay_controller.active)

    def select(self, identity):
        w = self.window
        if not self.can_inspect():
            w.history_panel.return_to_live()
            return
        try:
            record = w.history_recorder.repository.store.get(identity)
        except KeyError:
            w.history_panel.return_to_live()
            return
        if not self.active:
            self.saved = (w.canvas.source_image, w.canvas.transform, w.canvas.mode,
                          w.workspace.currentWidget(), w.inspector_pages.currentWidget(),
                          w.inspection_tabs.currentWidget(), w.canvas.contextual_evidence,
                          (w.canvas.width(), w.canvas.height()) if w.canvas.isVisible() else None,
                          w.canvas.tracked_dpr, w.size())
            self.mode_action.setVisible(True)
            w.workspace.setCurrentWidget(w.viewer_container)
        self.record = record
        w.update_secondary_viewer_toolbar()
        self._images = [ref for ref in artifacts(w.history_recorder.repository.store, record)
                        if ref.artifact_type in ('image', 'gameplay_recapture')]
        with QSignalBlocker(self.mode):
            self.mode.clear()
            for ref in self._images:
                self.mode.addItem(('Recaptured image' if ref.artifact_type == 'gameplay_recapture' else 'Input image') + ' · ' + ref.id)
            if not self._images: self.mode.addItem('Image unavailable')
        w.history_inspector.set_record(record)
        w.refresh_inspector_tabs(restore=w.history_inspector)
        self.draw(); w.update_action_states()

    def update_solver(self):
        w = self.window
        refs = [ref for ref in artifacts(w.history_recorder.repository.store, self.record) if ref.artifact_type == 'solver_result']
        analysis = None
        if refs:
            try: analysis = w.history_recorder.repository.payload(refs[-1].id)['analysis']
            except (KeyError, TypeError): pass
        dashboard = w.solver_dashboard
        values = {key: 'Unavailable' for key in dashboard.fields}
        if analysis is not None:
            def text(value): return str(getattr(value, 'value', value))
            values.update(counts=f"{len(analysis['safe'])} safe · {len(analysis['mines'])} mines · {len(analysis['unresolved'])} unresolved",
                          method=text(analysis['method']), completion=text(analysis['status']),
                          consistency=text(analysis['consistency']), nodes=str(analysis['nodes']),
                          search_calls=str(analysis['search_calls']), readiness='Historical · read-only')
            dashboard.status.setText('Historical solver result')
        else: dashboard.status.setText('Historical solver result unavailable')
        for key, value in values.items(): dashboard.fields[key].setText(value)

    def draw(self, *args):
        if not self.active: return
        w = self.window
        image = None
        if self._images and 0 <= self.mode.currentIndex() < len(self._images):
            try: image = w.history_recorder.repository.payload(self._images[self.mode.currentIndex()].id)
            except (KeyError, ValueError): pass
        w.canvas.set_image(image)
        w.canvas.set_visualization(None)
        w.content_label.setText('Historical · ' + (self.mode.currentText() if image is not None else 'Image unavailable'))
        w.legend_label.setText('Historical overlays unavailable'); w.legend_label.show()
        w.image_status.setText(f'Historical: {image.shape[1]} × {image.shape[0]}' if image is not None else 'Historical image unavailable')
        w.image_status.setToolTip('Recorded pixels; historical desktop mapping unavailable')
        w.viewer_content.clear_cursor_status()

    def cursor(self, inspection):
        if not self.active: self.window.viewer_content.update_cursor_status(inspection)
        else: self.window.cursor_status.setText(f'Historical pixels: {inspection.x:.3f}, {inspection.y:.3f} | Pixel: {inspection.pixel}')

    def return_to_live(self):
        if not self.active: return
        w = self.window
        image, transform, mode, workspace, inspector, inspection_panel, evidence, size, dpr, window_size = self.saved
        self.record = self.saved = None
        self._images = []
        self.mode_action.setVisible(False)
        w.canvas.set_image(image)
        w.canvas.set_contextual_evidence(evidence)
        w.workspace.setCurrentWidget(workspace); w.refresh_inspector_tabs(restore=inspector)
        w.inspection_tabs.setCurrentWidget(inspection_panel)
        w.update_action_states()
        w.redraw(); w.viewer_content.clear_cursor_status()
        if mode == 'manual':
            # Restore the transform after the live controls resize the canvas.
            w.viewer_layout.activate()
            new_size = (w.canvas.width(), w.canvas.height())
            resized = w.size() != window_size or w.canvas.tracked_dpr != dpr
            if resized and size is not None and min(*size, *new_size) > 0:
                transform = reanchor_viewport(transform, size, new_size, dpr, w.canvas.tracked_dpr)
            w.canvas.set_transform(transform)
