"""Real Qt widget regression for chain navigation and source-overlay lifecycle."""
import pytest

from tests.inspection.test_boundary_inspection import fixture
from tests.support.qt import delete_widget


def test_boundary_panel_navigation_and_snapshot_lifecycle():
    pytest.importorskip('PySide6')
    from PySide6.QtWidgets import QApplication
    from recognition_lab.diagnostics.boundary_panel import BoundaryPanel
    app = QApplication.instance() or QApplication([])
    panel = BoundaryPanel(); panel.resize(800, 700)
    try:
        state, groups, boundary = fixture(); identity = groups['observations'].id
        panel.set_context(state.snapshot, identity)
        assert panel.inspect.isEnabled() and panel.data is None
        assert panel.show_overlay.isEnabled() and panel.show_overlay.toolTip()
        panel.show_overlay.click()
        assert not panel.active and panel.overlay_for(state.snapshot, identity) is None
        panel.inspect.click(); panel.side.setCurrentText('Bottom')
        assert panel.overlay_for(state.snapshot, identity) is panel.overlay
        assert panel.chain.count() == 6
        assert panel.data.attempt is boundary.chains[0].attempts[1]
        panel.attempt.setCurrentIndex(0)
        assert panel.data.attempt is boundary.chains[0].attempts[0]
        assert panel.data.vote is None
        panel.space.setCurrentIndex(1)
        assert panel.response.unit == 'Screenshot px'
        assert panel.response.series[0][1][0] == 21.
        panel.response.resize(500, 180)
        assert not panel.response.grab().isNull()
        panel.set_context(state.snapshot, identity)
        assert panel.active
        panel.chain.setCurrentIndex(4)
        assert panel.data.prediction is None and not panel.response.series
        assert 'no_known_pixels' in panel.details.toPlainText()
        stale = state.snapshot
        state.replace(stale.result)
        assert panel.overlay_for(state.snapshot, identity) is None
        panel.set_context(state.snapshot, identity)
        assert panel.data is None and not panel.inspect.isEnabled()
        assert not panel.details.toPlainText()
        assert panel.overlay_for(stale, identity) is None
    finally:
        panel.close()
        delete_widget(panel)


def test_boundary_source_overlay_draws_on_real_skia_canvas():
    skia = pytest.importorskip('skia')
    from recognition_lab.inspection.boundary_inspection import boundary_context, build_boundary_diagnostic, source_overlay
    from recognition_lab.viewer.rendering import RecognitionStyle, draw_boundary_diagnostics
    state, groups, _ = fixture()
    context = boundary_context(state.snapshot, groups['observations'].id)
    diagnostic = build_boundary_diagnostic(context, 'bottom', chain_index=0, attempt_index=1)
    overlay = source_overlay(context, diagnostic)
    surface = skia.Surface(200,200)
    canvas = surface.getCanvas(); canvas.clear(skia.ColorBLACK)
    before = bytes(surface.makeImageSnapshot().tobytes())
    draw_boundary_diagnostics(canvas, overlay, RecognitionStyle(opacity=0), 1., 1.)
    assert bytes(surface.makeImageSnapshot().tobytes()) == before
    draw_boundary_diagnostics(canvas, overlay, RecognitionStyle(), 1., 1.)
    assert bytes(surface.makeImageSnapshot().tobytes()) != before
