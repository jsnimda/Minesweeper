"""Real Qt widget regression, requiring the application's Qt dependency."""

import pytest

from tests.inspection.test_phase_inspection import fixture


def test_phase_panel_selection_and_axis_navigation(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    from recognition_lab.diagnostics.phase_panel import PhasePanel
    app = QApplication.instance() or QApplication([])
    panel = PhasePanel(); panel.resize(800, 700)
    try:
        state, groups, _ = fixture()
        panel.set_context(state.snapshot, groups['preliminary'].children[0].id)
        assert panel.inspect.isEnabled() and panel.data is None
        panel.inspect.click()
        original = panel.data
        assert original is not None and original.scope == 'Local'
        panel.axis.setCurrentIndex(1)
        assert panel.data is original
        panel.phase.resize(500, 180)
        assert not panel.phase.grab().isNull()
        panel.set_context(state.snapshot, groups['preliminary'].children[0].id)
        assert panel.data is original
        panel.scope.setCurrentText('Global'); assert panel.data is None
        panel.inspect.click(); assert panel.data.scope == 'Global'
        panel.observation.setCurrentIndex(2)
        assert len(panel.phase.series) == 4
        assert 'Obs 1' in panel.details.toPlainText()
        panel.set_context(None, None)
        assert panel.data is None and not panel.inspect.isEnabled()
        assert not panel.phase.series and not panel.details.toPlainText()
    finally:
        panel.close()
