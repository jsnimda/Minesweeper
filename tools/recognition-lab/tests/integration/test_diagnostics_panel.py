from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QPushButton, QScrollArea

from recognition_lab.app import main_window
from recognition_lab.diagnostics import panel as panel_module
from recognition_lab.diagnostics.panel import DiagnosticsPanel
from recognition_lab.diagnostics.session_log import SessionLog


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


def test_tabs_placeholders_and_session_log_actions(app):
    log = SessionLog()
    log.add('info', 'startup', 'before panel')
    panel = DiagnosticsPanel(log)
    try:
        assert [panel.tabText(i) for i in range(panel.count())] == [
            'Diagnostics', 'Timeline', 'Raw performance', 'Phase / FFT', 'Boundaries', 'Logs']
        assert panel.widget(1) is panel.timeline and panel.timeline.active_trace_id is None
        assert panel.diagnostics.isReadOnly() and panel.performance.isReadOnly() and panel.log_view.isReadOnly()
        assert panel.diagnostics.placeholderText() == 'No image diagnostics available.'
        assert panel.performance.placeholderText() == 'No timing information available.'
        assert all(isinstance(panel.widget(i), QScrollArea) for i in (3, 4, 5))
        assert panel.log_view.toPlainText() == log.text()
        log.add('warning', 'test', 'new entry', 3)
        panel.refresh_log()
        buttons = {button.text(): button for button in panel.widget(5).widget().findChildren(QPushButton)}
        buttons['Copy log'].click()
        assert app.clipboard().text() == log.text() == panel.log_view.toPlainText()
        buttons['Clear log'].click()
        assert not log.text() and not panel.log_view.toPlainText()
    finally:
        panel.close()


def test_context_overlay_and_reports(app, monkeypatch):
    panel = DiagnosticsPanel(SessionLog())
    try:
        contexts = []
        monkeypatch.setattr(panel.phase_panel, 'set_context', lambda *args: contexts.append(('phase', args)))
        monkeypatch.setattr(panel.boundary_panel, 'set_context', lambda *args: contexts.append(('boundary', args)))
        snapshot, selection = object(), object()
        panel.set_context(snapshot, selection)
        assert contexts == [('phase', (snapshot, selection)), ('boundary', (snapshot, selection))]
        monkeypatch.setattr(panel.boundary_panel, 'overlay_for', lambda *args: (args, 'overlay'))
        assert panel.boundary_overlay(snapshot, selection) == ((snapshot, selection), 'overlay')
        signals = []
        panel.overlay_changed.connect(lambda: signals.append(True))
        panel.boundary_panel.overlay_changed.emit()
        assert signals == [True]
        frame = SimpleNamespace(diagnostics='Screenshot details')
        grid = SimpleNamespace(diagnostics={'rows': 8, 'columns': 9})
        provenance = SimpleNamespace(model_id=3, checkpoint_path='/model', checkpoint_sha256=None,
                                     fingerprint_status='unavailable', resolved_device='cpu')
        dense = SimpleNamespace(request=SimpleNamespace(provenance=provenance), payload_bytes=128)
        result, cell, model_ids = object(), object(), (1, 2, 3, 4)
        calls = []
        monkeypatch.setattr(panel_module, 'performance_report', lambda *args: calls.append(args) or 'Timing details')
        panel.update_reports(frame, result, grid, cell, dense, model_ids)
        assert panel.diagnostics.toPlainText() == ('Screenshot details\n\nSelected grid:\nrows: 8\ncolumns: 9'
            '\n\nDiagnostic re-inference (not original prediction):\nModel load ID: 3\nCheckpoint: /model'
            '\nSHA-256: unavailable\nDevice: cpu\nDense host output: 128 bytes')
        assert panel.performance.toPlainText() == 'Timing details'
        assert calls == [(result, grid, cell, dense, model_ids)]
        panel.update_reports(None, None, None, None, None, ())
        assert panel.performance.toPlainText() == 'Timing details' and len(calls) == 1
        panel.show_message('Monitor enumeration failed: unavailable')
        assert panel.diagnostics.toPlainText() == 'Monitor enumeration failed: unavailable'
    finally:
        panel.close()


def test_main_window_diagnostics_integration_and_monitor_failure(app, monkeypatch):
    early = SimpleNamespace(session_log=SessionLog())
    main_window.MainWindow.log_event(early, 'info', 'startup', 'early event')
    monkeypatch.setattr(main_window, 'SessionLog', lambda: early.session_log)
    def fail(backend):
        raise RuntimeError('unavailable')
    monkeypatch.setattr(main_window, 'monitors', fail)
    window = main_window.MainWindow()
    try:
        panel = window.diagnostics_panel
        assert window.diagnostics_dock.widget().layout().itemAt(1).widget() is panel
        assert panel.session_log is window.session_log
        assert 'early event' in panel.log_view.toPlainText()
        window.refresh_monitors()
        assert panel.diagnostics.toPlainText() == 'Monitor enumeration failed: unavailable'
        assert 'Monitor enumeration failed: RuntimeError: unavailable' in panel.log_view.toPlainText()
        calls = []
        panel.overlay_changed.connect(lambda: calls.append(True))
        panel.boundary_panel.overlay_changed.emit()
        assert calls == [True]
    finally:
        window.close()
        app.processEvents()
