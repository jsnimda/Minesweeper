from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
from cell_recognition.labels import VISIBLE_CLASSES

from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QMenu, QToolButton, QTreeWidgetItem
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, BoardAnalysis, Consistency

from recognition_lab.app.solver_dashboard import SolverDashboard
from recognition_lab.inspection.property_tree import PropertyTree
from recognition_lab.gameplay import GameplayPlan, select_guess
from recognition_lab.solver_controller import SolverResult
from tests.integration.test_gameplay_workflow import game
from tests.integration.test_capture_continuation import window


def test_dashboard_presents_deduction_guess_and_unavailable(app):
    actions = {key: QAction(key) for key in ('analyze_board', 'play_next_step', 'recapture_analyze')}
    panel = SolverDashboard(actions, SimpleNamespace(settings_changed=lambda *args: None))
    try:
        fields = panel.fields
        grid = SimpleNamespace(accepted_geometry=([0, 1, 2], [0, 1]))
        tree = panel.properties
        assert isinstance(tree, PropertyTree) and tree.topLevelItemCount() == 15
        triggered = []
        for action in actions.values():
            action.triggered.connect(triggered.append)
        panel.show()
        tree.setFocus()
        app.processEvents()
        tree.setCurrentItem(fields['counts'])
        panel.update_summary(grid, None, 'Analyzing board…', ['current solver analysis'], None)
        assert panel.status.text() == 'Analyzing board…'
        assert fields['counts'].text(1) == '—'
        analysis = BoardAnalysis(((0, 0),), (), ((0, 1),), AnalysisStatus.COMPLETE,
                                 Consistency.UNKNOWN, (), 23, 4, (), method=AnalysisMethod.BASIC)
        board = SimpleNamespace(rows=1, columns=2, extraction_valid=np.ones((1, 2), dtype=bool),
                                visible_predictions=np.full((1, 2), VISIBLE_CLASSES.index('hidden')))
        result = SolverResult(SimpleNamespace(recognition=SimpleNamespace(board=board)), analysis, 12.34)
        panel.update_summary(grid, result, '', [], GameplayPlan((), (), ((0, 0),)))
        assert tree.hasFocus() and tree.selectedItems() == [fields['counts']]
        QTest.keySequence(tree, QKeySequence.StandardKey.Copy)
        assert app.clipboard().text() == '1 safe · 0 mines · 1 unresolved'
        assert not triggered
        assert fields['grid'].text(1) == '1 × 2'
        assert fields['counts'].text(1) == '1 safe · 0 mines · 1 unresolved'
        assert fields['risk'].text(1) == '0.00%'
        assert fields['completion'].text(1) == 'complete' and fields['consistency'].text(1) == 'unknown'
        assert fields['next_step'].text(1) == '0 unflag · 0 flag · 1 reveal'
        assert fields['readiness'].text(1) == 'Ready'
        assert [fields[key].text(1) for key in ('duration', 'nodes', 'search_calls')] == ['12.3 ms', '23', '4']
        analysis = replace(analysis, safe=(), consistency=Consistency.CONSISTENT,
                           method=AnalysisMethod.LOCAL_PROBABILITY,
                           probabilities=(((0, 1), Fraction(1, 3)),))
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['mapping not verified'],
                             GameplayPlan(((0, 0),), ((0, 1),), ((0, 1),), Fraction(1, 3)))
        assert fields['risk'].text(1) == fields['guess'].text(1) == '33.33%'
        assert fields['next_step'].text(1) == '1 unflag · 1 flag · 1 reveal'
        assert fields['readiness'].text(1) == 'Requires: mapping not verified'
        for risk, label in [(Fraction(1, 20001), '<0.01%'), (Fraction(20000, 20001), '>99.99%')]:
            candidate = replace(analysis, probabilities=(((0, 1), risk),))
            panel.update_summary(grid, replace(result, analysis=candidate), '', [],
                                 GameplayPlan((), (), ((0, 1),), risk))
            assert fields['risk'].text(1) == fields['guess'].text(1) == label
        analysis = replace(analysis, status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN,
                           probabilities=(((0, 1), None),))
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['incomplete'], None)
        assert fields['risk'].text(1) == 'Unavailable'
        analysis = replace(analysis, status=AnalysisStatus.COMPLETE, consistency=Consistency.CONSISTENT,
                           mines=((0, 0),), probabilities=(((0, 0), Fraction(1)), ((0, 1), None)))
        panel.update_summary(grid, replace(result, analysis=analysis), '', [], None)
        assert fields['risk'].text(1) == 'Unavailable'
        board.extraction_valid[0, 1] = False
        analysis = replace(analysis, probabilities=(((0, 0), Fraction(1)), ((0, 1), Fraction(1, 3))))
        panel.update_summary(grid, replace(result, analysis=analysis), '', [], None)
        assert select_guess(analysis, board) is None
        assert fields['risk'].text(1) == 'Unavailable'
        analysis = replace(analysis, status=AnalysisStatus.BUDGET_EXHAUSTED, consistency=Consistency.UNKNOWN)
        panel.update_summary(grid, replace(result, analysis=analysis), '', ['incomplete'], None)
        assert fields['completion'].text(1) == 'budget exhausted' and fields['consistency'].text(1) == 'unknown'
        assert fields['guess'].text(1) == fields['next_step'].text(1) == '—'
        panel.update_summary(None, None, 'No current analysis', ['current solver analysis'], None)
        assert all(fields[key].text(1) == '—' for key in ('grid', 'counts', 'risk', 'method', 'duration', 'nodes'))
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
    assert fields['grid'].text(1) == '2 × 3'
    assert fields['counts'].text(1).startswith('1 safe')
    assert '1 reveal' in fields['next_step'].text(1)
    assert fields['readiness'].text(1) == 'Ready'
    def invalid_mapping():
        raise ValueError("mapping validation failed")
    monkeypatch.setattr(window, "verified_primary_mapping", invalid_mapping)
    window.update_action_states()
    assert fields['readiness'].text(1) != 'Ready'
    assert fields['readiness'].text(1)[len('Requires: '):] in window.actions['play_next_step'].toolTip()
    window.solver_budget.setValue(window.solver_budget.value() + 1)
    assert fields['counts'].text(1) == fields['risk'].text(1) == fields['next_step'].text(1) == '—'
    assert 'current solver analysis' in fields['readiness'].text(1)


def test_dashboard_clears_for_selection_and_recognition_changes(app, game):
    window = game.window
    selection = window.session.selection
    identity = selection.geometry_id()
    fields = window.solver_dashboard.fields
    selection.select(None)
    window.refresh_selection()
    assert fields['grid'].text(1) == fields['counts'].text(1) == fields['next_step'].text(1) == '—'
    selection.select(identity)
    window.refresh_selection()
    assert fields['counts'].text(1).startswith('1 safe')
    selection.clear_cell_result(identity)
    window.refresh_selection()
    assert fields['grid'].text(1) == '2 × 3'
    assert fields['counts'].text(1) == fields['risk'].text(1) == fields['next_step'].text(1) == '—'
    assert 'current solver analysis' in fields['readiness'].text(1)


def test_analyze_board_shows_solver_overlay_and_respects_visibility(app, game, monkeypatch):
    from PySide6.QtTest import QTest

    window = game.window
    controller = window.solver_controller
    analysis = controller.current_result.analysis
    controller._results.clear()
    monkeypatch.setattr('recognition_lab.solver_controller.analyze_board', lambda *args, **kwargs: analysis)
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


def test_property_context_copy_skips_headings_and_uses_latest_value(app, monkeypatch):
    tree = PropertyTree()
    heading = QTreeWidgetItem(tree, ['Section', ''])
    row = tree.add_property(heading, 'Name', 'Old')
    tree.set_value(row, 'Updated')
    tree.expandAll()
    tree.show()
    app.processEvents()
    menus = []

    class CopyMenu(QMenu):
        def exec(self, position):
            menus.append(position)
            self.actions()[0].trigger()

    monkeypatch.setattr('recognition_lab.inspection.property_tree.QMenu', CopyMenu)
    tree.setCurrentItem(heading)
    app.clipboard().setText('Previous')
    tree.actions()[0].trigger()
    tree.customContextMenuRequested.emit(tree.visualItemRect(heading).center())
    assert not menus and app.clipboard().text() == 'Previous'
    tree.customContextMenuRequested.emit(tree.visualItemRect(row).center())
    assert len(menus) == 1 and tree.selectedItems() == [row]
    assert app.clipboard().text() == row.toolTip(1) == row.text(1) == 'Updated'
    tree.close()


def test_global_count_setting_persists(window):
    from recognition_lab.app.main_window import MainWindow

    dashboard = window.solver_dashboard
    assert dashboard.use_global_mine_count.isChecked()
    assert not hasattr(dashboard, 'manual_mines') and not hasattr(dashboard, 'mines')
    window.app_settings.setValue('solver/total_mines', 42)
    dashboard.use_global_mine_count.setChecked(False)
    window.app_settings.sync()
    restored = MainWindow()
    assert not restored.solver_settings().use_global_mine_count
    restored.close()


def test_global_count_tooltip_transitions(app, game):
    window = game.window
    dashboard = window.solver_dashboard
    rows = [dashboard.fields[k] for k in ('total', 'counter', 'flags')]
    assert [dashboard.properties.topLevelItem(i).text(0) for i in range(2, 5)] == [
        'Global mine count', 'Recognized counter', 'Placed flags']
    for enabled, reason in [(None, 'No solver analysis.'), (False, 'disabled'),
                            (True, 'No associated mine-counter detection.'), (None, 'No solver analysis.')]:
        if enabled is None:
            window.solver_controller.settings_changed()
        else:
            dashboard.use_global_mine_count.setChecked(enabled)
            window.solver_controller.run()
            from tests.support.operations import deliver
            deliver(app, window.operations)
        assert all(row.text(1) == 'Unavailable' and reason in row.toolTip(1) for row in rows)
