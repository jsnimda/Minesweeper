from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QPushButton, QScrollArea, QSizePolicy,
                               QTabWidget, QTextEdit, QVBoxLayout, QWidget)

from .boundary_panel import BoundaryPanel
from .performance_report import performance_report
from .phase_panel import PhasePanel
from .timeline_panel import TimelinePanel


class DiagnosticsPanel(QTabWidget):
    overlay_changed = Signal()

    def __init__(self, session_log):
        super().__init__()
        self.session_log = session_log
        self.diagnostics = QTextEdit(); self.diagnostics.setReadOnly(True)
        self.performance = QTextEdit(); self.performance.setReadOnly(True)
        for report in (self.diagnostics, self.performance):
            report.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.diagnostics.setPlaceholderText('No image diagnostics available.')
        self.performance.setPlaceholderText('No timing information available.')
        self.addTab(self.diagnostics, 'Diagnostics')
        self.timeline = TimelinePanel()
        self.addTab(self.timeline, 'Timeline')
        self.addTab(self.performance, 'Raw performance')
        self.phase_panel = PhasePanel()
        self.addTab(self._scroll_panel(self.phase_panel), 'Phase / FFT')
        self.boundary_panel = BoundaryPanel()
        self.boundary_panel.overlay_changed.connect(self.overlay_changed.emit)
        self.addTab(self._scroll_panel(self.boundary_panel), 'Boundaries')
        log_panel = QWidget(); log_layout = QVBoxLayout(log_panel)
        self.log_view = QTextEdit(); self.log_view.setReadOnly(True)
        log_layout.addWidget(self.log_view)
        log_buttons = QHBoxLayout(); log_layout.addLayout(log_buttons)
        copy_log = QPushButton('Copy log'); copy_log.clicked.connect(self.copy_log)
        clear_log = QPushButton('Clear log'); clear_log.clicked.connect(self.clear_log)
        log_buttons.addWidget(copy_log); log_buttons.addWidget(clear_log); log_buttons.addStretch()
        self.addTab(self._scroll_panel(log_panel), 'Logs')
        self.refresh_log()

    def _scroll_panel(self, panel):
        scroll = QScrollArea(); scroll.setWidgetResizable(True); scroll.setWidget(panel)
        scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        return scroll

    def set_context(self, snapshot, selection):
        self.phase_panel.set_context(snapshot, selection)
        self.boundary_panel.set_context(snapshot, selection)

    def boundary_overlay(self, snapshot, selection):
        return self.boundary_panel.overlay_for(snapshot, selection)

    def show_message(self, message):
        self.diagnostics.setPlainText(message)

    def update_reports(self, frame, result, grid, cell, dense, model_ids):
        if not frame:
            return
        details = frame.diagnostics
        if grid is not None:
            details += '\n\nSelected grid:\n' + '\n'.join(f'{k}: {v}' for k,v in grid.diagnostics.items())
        if dense is not None:
            provenance = dense.request.provenance
            details += (f'\n\nDiagnostic re-inference (not original prediction):\n'
                        f'Model load ID: {provenance.model_id}\nCheckpoint: {provenance.checkpoint_path}\n'
                        f'SHA-256: {provenance.checkpoint_sha256 or provenance.fingerprint_status}\n'
                        f'Device: {provenance.resolved_device}\nDense host output: {dense.payload_bytes} bytes')
        self.diagnostics.setPlainText(details)
        self.performance.setPlainText(performance_report(result, grid, cell, dense, model_ids))

    def refresh_log(self):
        self.log_view.setPlainText(self.session_log.text())

    def copy_log(self):
        QApplication.clipboard().setText(self.session_log.text())

    def clear_log(self):
        self.session_log.clear(); self.log_view.clear()
