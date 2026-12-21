from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
from cell_recognition.labels import VISIBLE_CLASSES

from PySide6.QtGui import QAction
from PySide6.QtWidgets import QToolButton
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency

from recognition_lab.app.solver_dashboard import SolverDashboard
from recognition_lab.gameplay import GameplayPlan
from recognition_lab.solver_controller import SolverResult
from tests.integration.test_gameplay_workflow import game
from tests.integration.test_capture_continuation import window


def test_dashboard_presents_deduction_guess_and_unavailable(app):
    actions = {key: QAction(key) for key in ('analyze_board', 'play_next_step', 'recapture_analyze')}
    panel = SolverDashboard(actions, SimpleNamespace(settings_changed=lambda *args: None))
    try:
        fields = panel.fields
        grid = SimpleNamespace(accepted_geometry=([0, 1, 2], [0, 1]))
        analysis = BoardAnalysis(((0, 0),), (), ((0, 1),), AnalysisStatus.COMPLETE,
                                 Consistency.UNKNOWN, (), 23, 4, (), method=AnalysisMethod.BASIC)
        board = SimpleNamespace(rows=1, columns=2, extraction_valid=np.ones((1, 2), dtype=bool),
                                visible_predictions=np.full((1, 2), VISIBLE_CLASSES.index('hidden')))
        result = SolverResult(SimpleNamespace(recognition=SimpleNamespace(board=board)), analysis, 12.34)
        panel.update_summary(grid, result, '', [], GameplayPlan((), (), ((0, 0),)))
        assert fields['grid'].text() == '1 × 2'
        assert fields['counts'].text() == '1 safe · 0 mines · 1 unresolved'
        assert fields['risk'].text() == '0.00%'
        assert fields['completion'].text() == 'complete' and fields['consistency'].text() == 'unknown'
        assert fields['next_step'].text() == '0 unflag · 0 flag · 1 reveal'
        assert fields['readiness'].text() == 'Ready'
        assert [fields[key].text() for key in ('duration', 'nodes', 'search_calls')] == ['12.3 ms', '23', '4']
        analysis = replace(analysis, safe=(), consistency=Consistency.CONSISTENT,
                           method=AnalysisMethod.LOCAL_PROBABILITY,
                           probabilities=(((0, 1), Fraction(1, 3)),))
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['mapping not verified'],
                             GameplayPlan(((0, 0),), ((0, 1),), ((0, 1),), Fraction(1, 3)))
        assert fields['risk'].text() == fields['guess'].text() == '33.33%'
        assert fields['next_step'].text() == '1 unflag · 1 flag · 1 reveal'
        assert fields['readiness'].text() == 'Requires: mapping not verified'
        analysis = replace(analysis, status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN,
                           probabilities=(((0, 1), None),))
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['incomplete'], None)
        assert fields['risk'].text() == 'Unavailable'
        analysis = replace(analysis, status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT,
                           mines=((0, 0),), probabilities=(((0, 0), Fraction(1)), ((0, 1), None)))
        panel.update_summary(grid, replace(result, analysis=analysis), '', [], None)
        assert fields['risk'].text() == 'Unavailable'
        board.extraction_valid[0, 1] = False
        analysis = replace(analysis, probabilities=(((0, 0), Fraction(1)), ((0, 1), Fraction(1, 3))))
        panel.update_summary(grid, replace(result, analysis=analysis), '', [], None)
        assert fields['risk'].text() == 'Unavailable'
        analysis = replace(analysis, status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN)
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['incomplete'], None)
        assert fields['completion'].text() == 'budget exhausted' and fields['consistency'].text() == 'unknown'
        assert fields['guess'].text() == fields['next_step'].text() == '—'
        panel.update_summary(None, None, 'No current analysis', ['current solver analysis'], None)
        assert all(fields[key].text() == '—' for key in ('grid', 'counts', 'risk', 'method', 'duration', 'nodes'))
        buttons = [button for button in panel.findChildren(QToolButton) if button.defaultAction()]
        assert [button.defaultAction() for button in buttons] == list(actions.values())
        assert panel.settings_panel.isHidden() and panel.budget.value() == 10_000
        panel.settings_toggle.setChecked(True)
        assert not panel.settings_panel.isHidden()
    finally:
        panel.close()


def test_dashboard_tracks_readiness_and_result_invalidation(app, game, monkeypatch):
    window = game.window
    fields = window.solver_dashboard.fields
    window.refresh_selection()
    assert fields['grid'].text() == '2 × 3'
    assert fields['counts'].text().startswith('1 safe')
    assert '1 reveal' in fields['next_step'].text()
    assert fields['readiness'].text() == 'Ready'
    def invalid_mapping():
        raise ValueError("mapping validation failed")
    monkeypatch.setattr(window, "verified_primary_mapping", invalid_mapping)
    window.update_action_states()
    assert fields['readiness'].text() != 'Ready'
    assert fields['readiness'].text()[len('Requires: '):] in window.actions['play_next_step'].toolTip()
    window.solver_budget.setValue(window.solver_budget.value() + 1)
    assert fields['counts'].text() == fields['risk'].text() == fields['next_step'].text() == '—'
    assert 'current solver analysis' in fields['readiness'].text()


def test_dashboard_clears_for_selection_and_recognition_changes(app, game):
    window = game.window
    selection = window.session.selection
    identity = selection.geometry_id()
    fields = window.solver_dashboard.fields
    selection.select(None)
    window.refresh_selection()
    assert fields['grid'].text() == fields['counts'].text() == fields['next_step'].text() == '—'
    selection.select(identity)
    window.refresh_selection()
    assert fields['counts'].text().startswith('1 safe')
    selection.clear_cell_result(identity)
    window.refresh_selection()
    assert fields['grid'].text() == '2 × 3'
    assert fields['counts'].text() == fields['risk'].text() == fields['next_step'].text() == '—'
    assert 'current solver analysis' in fields['readiness'].text()


def test_analyze_board_shows_solver_overlay_and_respects_visibility(app, game, monkeypatch):
    from PySide6.QtTest import QTest

    window = game.window
    controller = window.solver_controller
    analysis = controller.current_result.analysis
    controller._results.clear()
    monkeypatch.setattr('recognition_lab.solver_controller.analyze_board', lambda *args, **kwargs: analysis)
    window.content_mode.setCurrentText('Source image')
    window.refresh_selection()
    window.canvas.setFixedSize(640, 480)
    window.show()
    app.processEvents()
    before = window.canvas.grab().toImage()

    assert window.solver_overlay.isChecked()
    assert window.actions['analyze_board'].isEnabled()
    window.actions['analyze_board'].trigger()
    for _ in range(50):
        if not window.operations.active:
            break
        QTest.qWait(20)
    result = controller.current_result
    assert result is not None and result.analysis is analysis
    shown = window.canvas.grab().toImage()
    assert shown != before

    window.solver_overlay.setChecked(False)
    assert window.canvas.grab().toImage() == before
    window.show_overlays.setChecked(False)
    hidden = window.canvas.grab().toImage()
    window.solver_overlay.setChecked(True)
    assert window.canvas.grab().toImage() == hidden
    window.show_overlays.setChecked(True)
    assert window.canvas.grab().toImage() == shown
    assert controller.current_result is result
