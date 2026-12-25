"""LAB.SOLVER.VIS.1b controls, preferences, outlines and history integration."""
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from recognition_lab.app.main_window import MainWindow
from recognition_lab.gameplay import GameplayPlan
from recognition_lab.viewer.solver_visualization import (GUESS_COLOR, REVEAL_OUTLINE_COLOR,
                                                         unconstrained_probability_color)
from tests.integration.test_capture_continuation import window
from tests.integration.test_gameplay_workflow import game, set_analysis
from tests.integration.test_gameplay_workflow import wait_for_gameplay
from tests.support.operations import deliver


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')

_NEW_KEYS = (
    'layers/separate_unconstrained_colors',
    'layers/unconstrained_probabilities',
    'layers/next_action_outlines',
    'layers/label_appearance',
)


class RecordingCanvas:
    def __init__(self):
        self.rects = []
        self.lines = []
        self.texts = []

    def save(self):
        pass

    def restore(self):
        pass

    def clipRect(self, *args):
        pass

    def drawRect(self, rect, paint):
        style = paint.getStyle()
        self.rects.append((tuple(rect), paint.getColor(), style))

    def drawLine(self, x1, y1, x2, y2, paint):
        self.lines.append((x1, y1, x2, y2, paint.getColor(), paint.getStrokeWidth()))

    def drawPath(self, path, paint):
        pass

    def drawString(self, text, *args):
        self.texts.append(text)

    def quickReject(self, rect):
        return False


def render_live(window):
    canvas = RecordingCanvas()
    window.canvas.visualization(canvas, 10, 1)
    return canvas


def history_execution(window, context):
    executions = [item for item in window.history_recorder.repository.store.children(context.id)]
    return executions[-1]


def test_solver_visualization_controls_defaults_persist_sparsely_and_restore(app):
    window = MainWindow()
    try:
        groups = window.layer_groups
        for control in (window.separate_unconstrained_colors, window.unconstrained_probabilities,
                        window.next_action_outlines, window.solver_probability_labels):
            assert groups['Solver'].isAncestorOf(control)
        assert groups['Solver'].isAncestorOf(window.label_appearance)
        assert window.separate_unconstrained_colors.isChecked()
        assert window.unconstrained_probabilities.isChecked()
        assert window.next_action_outlines.isChecked()
        assert window.label_appearance.currentData() == 'adaptive'
        assert [window.label_appearance.itemText(i) for i in range(window.label_appearance.count())] == [
            'Plain white', 'Black background', 'Adaptive']
        assert [window.label_appearance.itemData(i) for i in range(window.label_appearance.count())] == [
            'plain', 'background', 'adaptive']
        assert not any(window.app_settings.contains(key) for key in _NEW_KEYS)
        button = window.restore_layers_button
        assert not button.isEnabled()
        for control in (window.separate_unconstrained_colors, window.unconstrained_probabilities,
                        window.next_action_outlines):
            control.click()
            assert button.isEnabled()
            control.click()
            assert not button.isEnabled()
        window.label_appearance.setCurrentIndex(window.label_appearance.findData('background'))
        assert button.isEnabled()
        window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
        assert not button.isEnabled()

        window.separate_unconstrained_colors.setChecked(False)
        window.unconstrained_probabilities.setChecked(False)
        window.next_action_outlines.setChecked(False)
        window.label_appearance.setCurrentIndex(window.label_appearance.findData('plain'))
        assert window.app_settings.value('layers/separate_unconstrained_colors', type=bool) is False
        assert window.app_settings.value('layers/unconstrained_probabilities', type=bool) is False
        assert window.app_settings.value('layers/next_action_outlines', type=bool) is False
        assert window.app_settings.value('layers/label_appearance') == 'plain'
        # Separate colors stays stored independently while unconstrained probabilities are hidden.
        window.separate_unconstrained_colors.setChecked(True)
        window.unconstrained_probabilities.setChecked(False)
        assert not window.app_settings.contains('layers/separate_unconstrained_colors')
        assert window.app_settings.value('layers/unconstrained_probabilities', type=bool) is False
        window.separate_unconstrained_colors.setChecked(False)
        window.app_settings.sync()
    finally:
        window.close(); app.processEvents()

    reopened = MainWindow()
    try:
        assert not reopened.separate_unconstrained_colors.isChecked()
        assert not reopened.unconstrained_probabilities.isChecked()
        assert not reopened.next_action_outlines.isChecked()
        assert reopened.label_appearance.currentData() == 'plain'
        assert reopened.restore_layers_button.isEnabled()
        reopened.app_settings.sync()
    finally:
        reopened.close(); app.processEvents()

    window = MainWindow()
    try:
        window.app_settings.setValue('preferences/tooltips', False)
        window.app_settings.sync()
        window.restore_layers_button.click()
        assert window.separate_unconstrained_colors.isChecked()
        assert window.unconstrained_probabilities.isChecked()
        assert window.next_action_outlines.isChecked()
        assert window.label_appearance.currentData() == 'adaptive'
        assert not any(window.app_settings.contains(key) for key in _NEW_KEYS)
        assert window.app_settings.value('preferences/tooltips', type=bool) is False
        assert not window.restore_layers_button.isEnabled()
        window.app_settings.remove('preferences/tooltips')
        window.app_settings.sync()
    finally:
        window.close(); app.processEvents()


def test_solver_visibility_retains_subordinate_preferences(app):
    window = MainWindow()
    try:
        window.solver_overlay.setChecked(False)
        window.separate_unconstrained_colors.setChecked(False)
        window.unconstrained_probabilities.setChecked(False)
        window.next_action_outlines.setChecked(False)
        window.label_appearance.setCurrentIndex(window.label_appearance.findData('plain'))
        assert window.separate_unconstrained_colors.isEnabled()
        assert window.unconstrained_probabilities.isEnabled()
        assert window.next_action_outlines.isEnabled()
        assert window.label_appearance.isEnabled()
        assert not window.separate_unconstrained_colors.isChecked()
        assert not window.unconstrained_probabilities.isChecked()
        assert not window.next_action_outlines.isChecked()
        assert window.label_appearance.currentData() == 'plain'
        window.solver_overlay.setChecked(True)
        assert not window.separate_unconstrained_colors.isChecked()
        assert window.label_appearance.currentData() == 'plain'
    finally:
        window.close(); app.processEvents()


def test_changing_visualization_preferences_performs_no_work(app, game, monkeypatch):
    window = game.window
    context = window.history_recorder.record_capture(window.session.frame, region=False)
    before_children = window.history_recorder.repository.store.children(context.id)
    before_roots = tuple(window.performance_panel._roots)

    def unexpected(*args, **kwargs):
        pytest.fail('Visualization preference triggered unrelated work')

    monkeypatch.setattr(window.solver_controller, 'run', unexpected)
    monkeypatch.setattr(window.pipeline, 'recognize_cells', unexpected)
    monkeypatch.setattr(window.gameplay_controller, 'start', unexpected)
    monkeypatch.setattr(window.gameplay_controller, 'start_refresh', unexpected)
    for control in (window.separate_unconstrained_colors, window.unconstrained_probabilities,
                    window.next_action_outlines):
        control.click()
        render_live(window)
        control.click()
        render_live(window)
    for mode in ('plain', 'background', 'adaptive'):
        window.label_appearance.setCurrentIndex(window.label_appearance.findData(mode))
        render_live(window)
    assert window.history_recorder.repository.store.children(context.id) == before_children
    assert tuple(window.performance_panel._roots) == before_roots
    window.history_recorder.clear()
    window.app_settings.remove(_NEW_KEYS[0]); window.app_settings.remove(_NEW_KEYS[1])
    window.app_settings.remove(_NEW_KEYS[2]); window.app_settings.remove(_NEW_KEYS[3])
    window.app_settings.sync()


def test_live_next_action_outlines_use_actual_plan_and_are_independent(app, game, monkeypatch):
    window = game.window
    canvas = render_live(window)
    reveals = [rect for rect, color, style in canvas.rects
               if color == REVEAL_OUTLINE_COLOR and style == 1]  # kStroke_Style == 1
    assert reveals == [(6.0, 2.0, 10.0, 6.0)]
    assert not any(color == GUESS_COLOR for _, color, _ in canvas.rects)

    window.solver_probability_labels.setChecked(False)
    window.unconstrained_probabilities.setChecked(False)
    window.separate_unconstrained_colors.setChecked(False)
    canvas = render_live(window)
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in canvas.rects)

    window.next_action_outlines.setChecked(False)
    canvas = render_live(window)
    assert not any(color == REVEAL_OUTLINE_COLOR for _, color, _ in canvas.rects)
    window.next_action_outlines.setChecked(True)
    window.solver_overlay.setChecked(False)
    canvas = render_live(window)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR) for _, color, _ in canvas.rects)
    assert not any(color in (0x6622c55e, 0x66dc2626, 0x66000000) for _, color, _ in canvas.rects)
    window.solver_overlay.setChecked(True)

    set_analysis(window, unresolved=((0, 1), (0, 2)),
                 probabilities=(((0, 1), Fraction(1, 3)), ((0, 2), Fraction(1, 2))),
                 consistency=__import__('minesweeper.solver.analysis', fromlist=['Consistency']).Consistency.CONSISTENT,
                 method=__import__('minesweeper.solver.analysis', fromlist=['AnalysisMethod']).AnalysisMethod.LOCAL_PROBABILITY)
    canvas = render_live(window)
    guesses = [rect for rect, color, style in canvas.rects
               if color == GUESS_COLOR and style == 1]
    assert guesses == [(6.0, 2.0, 10.0, 6.0)]
    assert not any(color == REVEAL_OUTLINE_COLOR for _, color, _ in canvas.rects)

    def blocked():
        raise ValueError('mapping lost')

    monkeypatch.setattr(window, 'verified_primary_mapping', blocked)
    window.redraw(schedule_prediction=False)
    canvas = render_live(window)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR) for _, color, _ in canvas.rects)

    # Default paths render without outlines when the plan is blocked/incomplete.
    monkeypatch.setattr(window, 'verified_primary_mapping', lambda: None)
    result = window.solver_controller.current_result
    from minesweeper.solver.analysis import AnalysisStatus
    window.solver_controller._results[result.request.identity] = replace(
        result, analysis=replace(result.analysis, status=AnalysisStatus.BUDGET_EXHAUSTED,
                                 safe=((0, 2),), probabilities=(((0, 1), None),)))
    window.refresh_selection()
    canvas = render_live(window)
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in canvas.rects)
    assert not any(color == GUESS_COLOR for _, color, _ in canvas.rects)


def test_history_outlines_require_exact_recorded_plan_and_ignore_live_state(app, game):
    window = game.window
    context = window.history_recorder.record_capture(window.session.frame, region=False)
    window.solver_controller.run()
    deliver(app, window.operations)
    initial_result = window.solver_controller.current_result
    window.gameplay_controller.start()
    wait_for_gameplay(window)
    execution = history_execution(window, context)
    repo = window.history_recorder.repository
    plan_artifact, = [item for item in repo.store.execution_output_artifacts(execution.id)
                      if item.artifact_type == 'gameplay_plan']
    presented = repo.payload(plan_artifact.id)
    assert presented['actions']
    assert all(action['kind'] == 'reveal' for action in presented['actions'])
    recorded_reveal = tuple(action['cell'] for action in presented['actions'])
    panel, viewer = window.history_panel, window.history_viewer

    # Standalone solver history has no recorded gameplay plan.
    window.history_panel.return_to_live()
    window.solver_controller.run()
    deliver(app, window.operations)
    solver_execution = [item for item in repo.store.children(context.id)
                        if item.name == 'solver analysis'][-1]
    assert panel.select_record(solver_execution.id)
    assert viewer.solver is not None and viewer.action_plan is None
    canvas = render_live(window)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR) for _, color, _ in canvas.rects)

    # The before role is bound to the recorded plan and ignores changed live settings.
    window.history_panel.return_to_live()
    window.solver_dashboard.auto_flag.setChecked(False)
    window.solver_controller.settings_changed()
    assert panel.select_record((execution.id, 'before'))
    assert viewer.solver is not None
    assert viewer.action_plan is not None
    assert viewer.action_plan.reveal == recorded_reveal
    canvas = render_live(window)
    expected_color = (GUESS_COLOR if viewer.action_plan.guess_probability is not None
                      else REVEAL_OUTLINE_COLOR)
    assert any(color == expected_color for _, color, _ in canvas.rects)
    window.next_action_outlines.setChecked(False)
    canvas = render_live(window)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR) for _, color, _ in canvas.rects)
    window.next_action_outlines.setChecked(True)

    # The after role is a different solver result; never reuse the pre-action plan.
    assert panel.select_record((execution.id, 'after'))
    assert viewer.action_plan is None
    canvas = render_live(window)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR) for _, color, _ in canvas.rects)

    # Conflicting recorded plan evidence is omitted conservatively.
    original_decision = repo.gameplay_decision
    repo.gameplay_decision = lambda identity: (GameplayPlan((), (), ((0, 2),)), object())
    try:
        assert panel.select_record((execution.id, 'before'))
        assert viewer.action_plan is None
    finally:
        repo.gameplay_decision = original_decision
    window.history_panel.return_to_live()
    window.history_recorder.clear()
    window.solver_dashboard.auto_flag.setChecked(True)
    window.app_settings.remove('layers/next_action_outlines')
    window.app_settings.remove('layers/unconstrained_probabilities')
    window.app_settings.remove('layers/separate_unconstrained_colors')
    window.app_settings.remove('layers/label_appearance')
    window.app_settings.sync()
    assert initial_result is not None


def test_history_context_changes_do_not_write_new_preferences(app, game):
    window = game.window
    context = window.history_recorder.record_capture(window.session.frame, region=False)
    window.solver_controller.run()
    deliver(app, window.operations)
    execution = history_execution(window, context)
    writes = []
    settings = window.app_settings
    original_set = settings.setValue
    original_remove = settings.remove

    def record_set(key, *args):
        if key in _NEW_KEYS:
            writes.append(('set', key))
        return original_set(key, *args)

    def record_remove(key):
        if key in _NEW_KEYS:
            writes.append(('remove', key))
        return original_remove(key)

    settings.setValue = record_set
    settings.remove = record_remove
    try:
        assert window.history_panel.select_record(execution.id)
        window.history_panel.return_to_live()
    finally:
        settings.setValue = original_set
        settings.remove = original_remove
    assert writes == []
    assert not any(settings.contains(key) for key in _NEW_KEYS)
    window.history_recorder.clear()


def test_unconstrained_visibility_and_separate_color_preferences_affect_live_render(app, game):
    window = game.window
    # Replace the current analysis with evidence containing one constrained and one unconstrained cell.
    from minesweeper.solver.analysis import (AnalysisMethod, AnalysisStatus, BoardAnalysis,
                                             Consistency, GlobalWeighting)
    from minesweeper.solver.components import Component
    from minesweeper.solver.model_counting import ModelCountStatus
    result = window.solver_controller.current_result
    component = Component(((0, 0), (1, 0)), ())
    count = __import__('types').SimpleNamespace(partition_index=0, variables=((0, 0), (1, 0)),
                                                status=ModelCountStatus.COMPLETE)
    analysis = BoardAnalysis((), (), ((0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)),
                             AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 0, 0, (),
                             method=AnalysisMethod.GLOBAL_PROBABILITY,
                             probabilities=(((0, 0), Fraction(1, 4)), ((0, 1), Fraction(1, 2)),
                                            ((0, 2), None), ((1, 0), Fraction(1, 2)),
                                            ((1, 1), Fraction(3, 4)), ((1, 2), None)),
                             counting=(count,), partition=(component,),
                             global_weighting=GlobalWeighting(2, 0, 0, 2, 4, 6, 1))
    window.solver_controller._results[result.request.identity] = replace(result, analysis=analysis)
    window.solver_probability_labels.setChecked(True)
    window.next_action_outlines.setChecked(False)
    window.refresh_selection()
    canvas = render_live(window)
    fills = [color for _, color, style in canvas.rects if style == 0]
    assert unconstrained_probability_color(Fraction(3, 4)) in fills
    assert unconstrained_probability_color(Fraction(1, 2)) in fills  # (0, 1) is outside component
    assert '25%' in canvas.texts and '75%' in canvas.texts
    window.separate_unconstrained_colors.setChecked(False)
    canvas = render_live(window)
    fills = [color for _, color, style in canvas.rects if style == 0]
    assert unconstrained_probability_color(Fraction(3, 4)) not in fills
    window.separate_unconstrained_colors.setChecked(True)
    window.unconstrained_probabilities.setChecked(False)
    canvas = render_live(window)
    fills = [color for _, color, style in canvas.rects if style == 0]
    assert unconstrained_probability_color(Fraction(3, 4)) not in fills
    assert unconstrained_probability_color(Fraction(1, 2)) not in fills
    assert '25%' in canvas.texts and '75%' not in canvas.texts
    # Re-enabling restores the configured separate blue gradient.
    assert window.separate_unconstrained_colors.isChecked()
    window.unconstrained_probabilities.setChecked(True)
    canvas = render_live(window)
    assert unconstrained_probability_color(Fraction(3, 4)) in [c for _, c, _ in canvas.rects]
    window.history_recorder.clear()
    window.solver_probability_labels.setChecked(False)
    window.next_action_outlines.setChecked(True)
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()


def test_live_adaptive_probability_label_uses_screenshot_and_enabled_fill(app, window, monkeypatch):
    from types import SimpleNamespace
    from cell_recognition.labels import VISIBLE_CLASSES
    from recognition_lab.capture.frame import Frame
    from recognition_lab.recognition.results import CellRecognition
    from tests.support.cells import board, grids_result, publish, recognition

    class TextCanvas(RecordingCanvas):
        def __init__(self):
            super().__init__()
            self.colors = {}

        def drawString(self, text, *args):
            paint = args[-1]
            self.texts.append(text)
            self.colors[text] = paint.getColor()

    def render_for(value):
        window.set_frame(Frame(value, None, 'test'))
        prediction = board()
        prediction.extraction_valid[:] = True
        prediction.visible_predictions[:] = VISIBLE_CLASSES.index('hidden')
        result = grids_result(prediction)
        window.recognition_controller.accept_result(result)
        selection = window.session.selection
        selection.select(selection.snapshot.geometry_id(0))
        cell = publish(selection, recognition(window.session.frame.image, result, result.grids[0], prediction))
        analysis = SimpleNamespace(
            method=__import__('minesweeper.solver.analysis', fromlist=['AnalysisMethod']).AnalysisMethod.LOCAL_PROBABILITY,
            status=__import__('minesweeper.solver.analysis', fromlist=['AnalysisStatus']).AnalysisStatus.COMPLETE,
            consistency=__import__('minesweeper.solver.analysis', fromlist=['Consistency']).Consistency.CONSISTENT,
            safe=(), mines=(), unresolved=((0, 0),),
            probabilities=(((0, 0), Fraction(1, 2)),),
        )
        solver = SimpleNamespace(request=SimpleNamespace(identity=selection.geometry_id(), recognition=cell),
                                 analysis=analysis)
        monkeypatch.setattr(window.solver_controller, 'results', lambda: ((selection.geometry_id(), solver),))
        window.cell_visible.setChecked(False)
        window.solver_overlay.setChecked(True)
        window.solver_probability_labels.setChecked(True)
        window.next_action_outlines.setChecked(False)
        window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
        window.redraw()
        canvas = TextCanvas()
        window.canvas.visualization(canvas, 10, 1)
        return canvas.colors['50%']

    assert render_for(np.full((20, 32, 3), 255, np.uint8)) == 0xFF000000
    assert render_for(np.zeros((20, 32, 3), np.uint8)) == 0xFFFFFFFF
    window.solver_probability_labels.setChecked(False)
    window.next_action_outlines.setChecked(True)
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()


# --- VIS.1b final review integration regressions ---

def test_solver_legend_describes_current_preferences_and_symbols(app, game):
    window = game.window
    legend = window.solver_overlay_legend.text()
    assert 'red flag proved mine' in legend
    assert 'amber cross unverified flag' in legend
    assert 'red cross safe flag' in legend
    assert 'Green/yellow outline: reveal/guess' in legend
    window.next_action_outlines.setChecked(False)
    legend = window.solver_overlay_legend.text()
    assert 'Outlines off' in legend and 'outline:' not in legend
    window.next_action_outlines.setChecked(True)

    set_analysis(window, unresolved=((0, 1),),
                 probabilities=(((0, 1), Fraction(1, 3)),),
                 consistency=__import__('minesweeper.solver.analysis',
                                         fromlist=['Consistency']).Consistency.CONSISTENT,
                 method=__import__('minesweeper.solver.analysis',
                                   fromlist=['AnalysisMethod']).AnalysisMethod.LOCAL_PROBABILITY)
    legend = window.solver_overlay_legend.text()
    assert 'Local mine probability' in legend and 'blue unconstrained risk' in legend
    window.separate_unconstrained_colors.setChecked(False)
    legend = window.solver_overlay_legend.text()
    assert 'blue' not in legend and 'yellow-orange-red risk' in legend
    window.separate_unconstrained_colors.setChecked(True)
    window.unconstrained_probabilities.setChecked(False)
    legend = window.solver_overlay_legend.text()
    assert 'unconstrained hidden' in legend
    window.unconstrained_probabilities.setChecked(True)
    window.history_recorder.clear()
    window.next_action_outlines.setChecked(True)
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()


def test_live_action_outline_readiness_updates_without_unrelated_repaint(app, game, monkeypatch):
    window = game.window
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in render_live(window).rects)

    def blocked():
        raise ValueError('mapping lost')

    monkeypatch.setattr(window, 'verified_primary_mapping', blocked)
    window.update_action_states()
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR)
                   for _, color, _ in render_live(window).rects)

    monkeypatch.setattr(window, 'verified_primary_mapping', lambda: None)
    window.update_action_states()
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in render_live(window).rects)

    window.capture_in_progress = True
    try:
        window.update_action_states()
        assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR)
                       for _, color, _ in render_live(window).rects)
    finally:
        window.capture_in_progress = False
    window.update_action_states()
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in render_live(window).rects)

    # Solver settings invalidation removes the result and its outline promptly.
    window.solver_budget.setValue(window.solver_budget.value() - 1)
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR)
                   for _, color, _ in render_live(window).rects)
    window.history_recorder.clear()


def test_source_replacement_clears_outline_and_presentation_cache(app, game):
    from recognition_lab.capture.frame import Frame

    window = game.window
    result = window.solver_controller.current_result
    assert any(color == REVEAL_OUTLINE_COLOR for _, color, _ in render_live(window).rects)
    assert window._solver_presentation_cache
    window.set_frame(Frame(np.zeros((20, 32, 3), np.uint8), None, 'replacement'))
    assert window.solver_controller.current_result is None
    assert not any(color in (GUESS_COLOR, REVEAL_OUTLINE_COLOR)
                   for _, color, _ in render_live(window).rects)
    assert window._solver_presentation_cache == {}
    assert result is not None
    window.history_recorder.clear()


def test_main_presentation_cache_reused_for_unchanged_evidence_and_released(app, game, monkeypatch):
    from recognition_lab.app import main_window as main_module

    window = game.window
    calls = []
    original = main_module.prepare_solver_presentation

    def counting_prepare(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(main_module, 'prepare_solver_presentation', counting_prepare)
    window._solver_presentation_cache.clear()
    calls.clear()
    window.redraw(schedule_prediction=False)
    assert len(calls) == 1
    window.separate_unconstrained_colors.setChecked(False)
    window.unconstrained_probabilities.setChecked(False)
    window.next_action_outlines.setChecked(False)
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('plain'))
    assert len(calls) == 1
    window.redraw(schedule_prediction=False)
    assert len(calls) == 1

    result = window.solver_controller.current_result
    replacement = replace(result, analysis=replace(result.analysis))
    window.solver_controller._results[result.request.identity] = replacement
    window.refresh_selection()
    assert len(calls) == 2

    window.solver_controller._results.clear()
    window.refresh_selection()
    assert window._solver_presentation_cache == {}
    window.history_recorder.clear()
    window.separate_unconstrained_colors.setChecked(True)
    window.unconstrained_probabilities.setChecked(True)
    window.next_action_outlines.setChecked(True)
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()


def test_history_presentation_cache_reused_and_released(app, game, monkeypatch):
    from recognition_lab.inspection import history_viewer as history_module

    window = game.window
    context = window.history_recorder.record_capture(window.session.frame, region=False)
    window.solver_controller.run()
    deliver(app, window.operations)
    execution = history_execution(window, context)
    calls = []
    original = history_module.prepare_solver_presentation

    def counting_prepare(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(history_module, 'prepare_solver_presentation', counting_prepare)
    assert window.history_panel.select_record(execution.id)
    assert len(calls) == 1
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('background'))
    window.separate_unconstrained_colors.setChecked(False)
    window.unconstrained_probabilities.setChecked(False)
    window.next_action_outlines.setChecked(False)
    assert len(calls) == 1
    window.canvas.grab() if window.canvas.isVisible() else None
    assert len(calls) == 1
    window.history_panel.return_to_live()
    assert window.history_viewer.solver_presentation is None
    window.history_recorder.clear()
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
    window.separate_unconstrained_colors.setChecked(True)
    window.unconstrained_probabilities.setChecked(True)
    window.next_action_outlines.setChecked(True)
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()


def test_narrow_layers_dock_shows_new_solver_controls(app):
    window = MainWindow()
    try:
        window.inspection_tabs.setCurrentWidget(window.layers_panel)
        window.show()
        scroll, = window.layers_panel.findChildren(__import__(
            'PySide6.QtWidgets', fromlist=['QScrollArea']).QScrollArea)
        window.resizeDocks([window.inspection_dock], [220], __import__(
            'PySide6.QtCore', fromlist=['Qt']).Qt.Orientation.Horizontal)
        for _ in range(3):
            app.processEvents()
        for widget in (window.separate_unconstrained_colors, window.unconstrained_probabilities,
                       window.next_action_outlines, window.label_appearance):
            scroll.ensureWidgetVisible(widget)
            app.processEvents()
            assert not widget.visibleRegion().isEmpty()
    finally:
        window.close(); app.processEvents()


def test_nonadaptive_rendering_skips_backdrop_construction(app, game, monkeypatch):
    from recognition_lab.app import main_window as main_module

    window = game.window
    created = []
    original = main_module.LabelBackdrop

    class CountingBackdrop(original):
        def __init__(self, *args, **kwargs):
            created.append(True)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(main_module, 'LabelBackdrop', CountingBackdrop)
    for mode in ('plain', 'background'):
        window.label_appearance.setCurrentIndex(window.label_appearance.findData(mode))
        render_live(window)
        assert created == []
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
    render_live(window)
    assert created
    window.history_recorder.clear()
    window.label_appearance.setCurrentIndex(window.label_appearance.findData('adaptive'))
    for key in _NEW_KEYS:
        window.app_settings.remove(key)
    window.app_settings.sync()
