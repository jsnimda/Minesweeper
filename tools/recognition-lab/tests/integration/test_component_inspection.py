import gc
import weakref
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import skia
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QTreeWidgetItemIterator

from minesweeper.solver.analysis import (AnalysisMethod, AnalysisStatus, BoardAnalysis,
                                         ComponentStatistics, Consistency, CountingStatistics)
from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.deduction import DeductionStatus
from minesweeper.solver.model_counting import ModelCountStatus
from recognition_lab.inspection.component_inspection import solver_sections
from recognition_lab.inspection.explorer import explorer_items, solver_item
from recognition_lab.recognition.state import ResultId
from recognition_lab.solver_evidence import GlobalMineCount, SolverEvidence, SolverSettings
from recognition_lab.viewer.component_visualization import PALETTE, prepare_components
from tests.integration.test_capture_continuation import window
from tests.integration.test_gameplay_workflow import game, wait_for_gameplay
from tests.support.cells import board, grids_result, publish, recognition
from tests.support.operations import deliver


def evidence():
    first = Component(((0, 0), (0, 2)), (Constraint((0, 1), frozenset({(0, 0), (0, 2)}), 1),))
    second = Component(((1, 0), (1, 1), (1, 2)), (
        Constraint((0, 0), frozenset({(1, 0), (1, 1)}), 1),
        Constraint((0, 2), frozenset({(1, 1), (1, 2)}), 1)))
    stats = ComponentStatistics(first.variables, DeductionStatus.COMPLETE, 8, 3)
    count = CountingStatistics(((1, 0), (1, 2)), ModelCountStatus.COMPLETE, 12, 1,
                               second.constraints[:1], 2**80)
    analysis = BoardAnalysis((), (), (), AnalysisStatus.CONTRADICTORY, Consistency.CONTRADICTORY,
                             ('global contradiction',), 20, 4, (stats,), counting=(count,),
                             partition=(first, second))
    return SolverEvidence(None, analysis, SimpleNamespace(board=board()), SolverSettings(), GlobalMineCount(None))


def properties(value, kind, index=None):
    identity = ResultId(None, kind, 1, index)
    return {section.title: {p.name: p.value for p in section.properties}
            for section in solver_sections(identity, value)}


@pytest.mark.parametrize('partition,label,count', [
    (None, 'Constraint components', 'Unavailable'),
    ((), 'Constraint components (0)', '0'),
    (evidence().analysis.partition[:1], 'Constraint components (1)', '1'),
])
def test_basic_partition_availability(partition, label, count):
    value = evidence()
    value = replace(value, analysis=replace(value.analysis, method=AnalysisMethod.BASIC,
                                            partition=partition, components=(), counting=()))
    item = solver_item(ResultId(object(), 'geometry', 1), value)
    collection, = item.children
    assert collection.label == label
    assert collection.summary == ('Unavailable' if partition is None else '')
    assert properties(value, 'solver')['Solver analysis']['Constraint components'] == count
    aggregate = properties(value, 'components')['Constraint components']
    assert aggregate['Components'] == count
    if not partition:
        assert aggregate['Smallest component (variables)'] == 'Unavailable'
    else:
        assert properties(value, 'component', 0)['Deduction']['Status'] == 'Not searched'


def test_original_partition_and_search_stages():
    value = evidence()
    aggregate = properties(value, 'components')['Constraint components']
    assert [aggregate[k] for k in ('Components', 'Original variables', 'Original constraints',
                                   'Deduction searched', 'Counting searched')] == ['2', '5', '3', '1', '1']
    first = properties(value, 'component', 0)
    assert first['Deduction']['Proven safe cells'] == '0'
    assert first['Probability counting']['Status'] == 'Not searched'
    second = properties(value, 'component', 1)
    assert list(second) == ['Structure', 'Deduction', 'Probability counting']
    assert second['Structure']['Original variables'] == '3'
    assert second['Structure']['Original constraints'] == '2'
    assert second['Deduction']['Search nodes'] == 'Unavailable'
    count = second['Probability counting']
    assert count['Remaining variables'] == '2' and count['Constraints'] == '1'
    assert count['Local satisfying assignments'] == str(2**80)
    assert count['Status'] == 'complete'
    assert properties(value, 'solver')['Solver analysis']['Consistency'] == 'contradictory'
    for status, total, text in [(ModelCountStatus.BUDGET_EXHAUSTED, None, 'Unavailable'),
                                (ModelCountStatus.CONTRADICTORY, 0, '0')]:
        analysis = value.analysis
        record = replace(analysis.counting[0], status=status, model_total=total)
        deduction = replace(analysis.components[0], status=DeductionStatus.BUDGET_EXHAUSTED)
        updated = replace(value, analysis=replace(analysis, counting=(record,), components=(deduction,)))
        assert properties(updated, 'component', 1)['Probability counting']['Local satisfying assignments'] == text
        assert properties(updated, 'component', 0)['Deduction']['Status'] == 'budget exhausted'
        assert properties(updated, 'components')['Constraint components']['Counting completed'] == '0'


def test_overlay_fractional_cells_and_clipping():
    value = evidence()
    all_components = prepare_components(value, None)
    single = prepare_components(value, 0)
    assert [v[1] for v in all_components.variables] == [PALETTE[0]] * 2 + [PALETTE[1]] * 3
    assert all(v[2] is None for v in all_components.variables)
    assert [v[2] for v in prepare_components(value, 1).variables] == ['A', 'B', 'C']
    assert tuple(single.variables[0][0]) == (2.25, 1.5, 4.5, 3.25)
    assert tuple(single.clues[0]) == (4.5, 1.5, 8.25, 3.25)

    def render(overlay, *, background=skia.ColorWHITE, **options):
        surface = skia.Surface(240, 200)
        canvas = surface.getCanvas()
        canvas.clear(background)
        canvas.scale(20, 20)
        canvas.clipRect(skia.Rect.MakeLTRB(0, 0, 9, 10))
        overlay.draw(canvas, 20, 1, **dict(dict(variables=True, clues=True, names=False, opacity=.35), **options))
        return surface.makeImageSnapshot().toarray()

    pixels = render(single)
    assert np.all(pixels[45, 120] == 255) and np.all(pixels[110, 60] == 255)
    assert np.all(pixels[:, 180:] == 255)
    assert np.any(pixels[45, 60] != 255) and np.any(pixels[30, 120] != 255)
    assert np.all(render(single, variables=False, clues=False) == 255)
    assert np.all(render(single, clues=False)[30, 120] == 255)
    transparent = render(single, opacity=0)
    assert np.all(transparent[45, 60] == 255) and np.any(transparent[30, 60] != 255)
    dark = render(single, opacity=0, background=skia.ColorBLACK)
    assert not np.array_equal(dark, render(single, opacity=0, names=True, background=skia.ColorBLACK))
    names = render(single, variables=False, clues=False, names=True, background=skia.ColorBLACK)
    assert np.any(names[:, :, :3] != 0)
    assert np.all(names[:, 180:, :3] == 0)
    combined = render(single, names=True, probability_labels=True)
    assert np.array_equal(combined[:, :90], pixels[:, :90])
    surface = skia.Surface(240, 200)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorWHITE)
    canvas.scale(20, 20)
    single.draw(canvas, 20, 2, variables=False, clues=False, names=True, opacity=0)
    assert np.all(surface.makeImageSnapshot().toarray() == 255)
    assert np.any(render(all_components)[110, 60] != 255)
    assert np.array_equal(render(all_components), render(all_components, names=True))
    assert not np.array_equal(pixels, render(single, names=True))


def test_names_beyond_z():
    value = evidence()
    value.cell.board.columns = 28
    value.cell.board.x_edges = np.arange(29)
    component = Component(tuple((0, i) for i in reversed(range(28))), ())
    value = replace(value, analysis=replace(value.analysis, partition=(component,)))
    names = {int(rect.left()): name for rect, _, name in prepare_components(value, 0).variables}
    assert [names[i] for i in (0, 25, 26, 27)] == ['A', 'Z', 'AA', 'AB']


def items(window):
    iterator = QTreeWidgetItemIterator(window.result_tree)
    result = {}
    while iterator.value() is not None:
        item = iterator.value()
        identity = item.data(0, Qt.ItemDataRole.UserRole)
        result[identity.kind, identity.subindex] = item
        iterator += 1
    return result


def test_live_selection_and_preferences(app, game, monkeypatch):
    w = game.window
    controller = w.solver_controller
    w.history_recorder.record_capture(w.session.frame, region=False)
    controller.run()
    deliver(app, w.operations)
    result = controller.current_result
    selection = w.session.selection
    owner = selection.geometry_id()
    tree = items(w)
    collection = tree['components', None]
    component = tree['component', 0]
    assert collection.parent() is tree['solver', None]
    assert collection.parent().parent().text(0) == 'Grid'
    assert not collection.isExpanded() and component.text(0) == 'Component 1'
    assert component.text(1) == '3 variables'
    viewport = w.canvas.transform
    history = w.history_recorder
    roots = w.performance_panel._roots
    records = history.repository.store.children(history.current_context.id)

    def unexpected(*args, **kwargs):
        pytest.fail('Presentation requested additional work')

    monkeypatch.setattr(controller, 'run', unexpected)
    monkeypatch.setattr(w.pipeline, 'recognize_cells', unexpected)
    monkeypatch.setattr(w.gameplay_controller, 'start', unexpected)
    settings = w.app_settings
    writes = []
    for method in ('setValue', 'remove'):
        original = getattr(settings, method)
        monkeypatch.setattr(settings, method, lambda *args, original=original: (writes.append(args), original(*args)))
    layers = w.component_layers
    w.result_tree.setCurrentItem(collection)
    assert layers.group.isChecked() and not w.solver_overlay.isChecked()
    assert layers.opacity.value() == 35 and layers.names.isChecked()
    assert all(name is None for _, _, name in layers.overlay.variables)
    w.result_tree.setCurrentItem(component)
    identity = selection.selected
    assert selection.resolve() is result.evidence and selection.geometry_id() == owner
    assert not writes
    assert [s.title for s in w.inspector_controller.sections] == ['Structure', 'Deduction', 'Probability counting']
    tree = w.inspector_controller.inspect
    row = tree.topLevelItem(0).child(0)
    tree.setCurrentItem(row)
    tree.copy_inspect_value()
    assert app.clipboard().text() == row.toolTip(1) == '1'
    prepared = layers.overlay
    w.cell_visible.setChecked(True)
    w.cell_overlay.setCurrentText('Predicted states')
    w.solver_overlay.setChecked(True)
    w.solver_probability_labels.setChecked(True)

    def labels():
        surface = skia.Surface(64, 64)
        canvas = surface.getCanvas()
        texts = []

        class Recorder:
            def __getattr__(self, key):
                return getattr(canvas, key)

            def drawString(self, text, *args):
                texts.append(text)
                canvas.drawString(text, *args)

        w.canvas.visualization(Recorder(), 40, 1)
        assert layers.overlay is prepared and selection.selected == identity
        assert w.canvas.transform == viewport
        return texts

    combined = labels()
    assert {'A', 'B', 'C'} <= set(combined)
    assert any(text.endswith('%') for text in combined)
    w.solver_probability_labels.setChecked(False)
    assert sorted(labels()) == sorted(text for text in combined if not text.endswith('%'))
    w.solver_probability_labels.setChecked(True)
    assert labels() == combined
    layers.names.setChecked(False)
    assert not {'A', 'B', 'C'}.intersection(labels())
    w.solver_probability_labels.setChecked(False)
    w.cell_visible.setChecked(False)
    layers.variables.setChecked(False)
    layers.clues.setChecked(False)
    layers.opacity.setValue(57)
    w.solver_overlay.setChecked(True)
    layers.group.setChecked(False)
    assert w.solver_overlay.isChecked() and not layers.group.isChecked()
    layers.group.setChecked(True)
    assert not any(c.isChecked() for c in (layers.names, layers.variables, layers.clues))
    writes.clear()
    w.result_tree.setCurrentItem(collection.parent())
    assert not layers.group.isChecked() and w.solver_overlay.isChecked()
    assert w.inspector_controller.sections[0].title == 'Solver analysis'
    w.result_tree.setCurrentItem(component)
    assert not writes and layers.opacity.value() == 57 and not layers.names.isChecked()
    assert w.canvas.transform == viewport and controller.current_result is result
    assert history.repository.store.children(history.current_context.id) == records
    assert w.performance_panel._roots == roots
    assert not game.capture and not game.mouse.clicks and not w.operations.active
    controller._results[owner] = replace(result, evidence=replace(result.evidence))
    w.refresh_selection()
    assert selection.snapshot.resolve(identity) is None and selection.selected == owner
    assert layers.overlay is None
    controller.settings_changed()
    assert ('solver', None) not in items(w)


def test_history_identity_and_clear(app, game):
    w = game.window
    recorder = w.history_recorder
    context = recorder.record_capture(w.session.frame, region=False)
    for _ in range(2):
        w.solver_controller.run()
        deliver(app, w.operations)
    old, new = recorder.repository.store.children(context.id)
    live = w.solver_controller.current_result.evidence
    w.result_tree.setCurrentItem(items(w)['component', 0])
    identity = w.session.selection.selected
    assert w.history_panel.select_record(old.id)
    presentation = w.history_viewer.presentation
    w.result_tree.setCurrentItem(items(w)['component', 0])
    selected = presentation.selected
    assert selected != identity and selected.subindex == identity.subindex
    assert presentation.resolve(selected) is w.history_viewer.solver.evidence
    assert presentation.resolve(selected) is not live
    assert presentation.resolve(identity) is None
    assert w.component_layers.overlay is not None
    w.component_layers.opacity.setValue(42)
    old_ref = weakref.ref(presentation.resolve(selected))
    assert w.history_panel.select_record(new.id)
    assert w.history_viewer.presentation.resolve(selected) is None
    assert w.history_panel.select_record(context.id)
    assert ('solver', None) not in items(w)
    w.clear_history()
    del presentation, selected
    gc.collect()
    assert old_ref() is None
    assert w.component_layers.opacity.value() == 42
    assert w.history_viewer.presentation is None
    assert w.session.selection.selected == identity and w.session.selection.resolve() is live
    assert w.component_layers.overlay is not None


@pytest.mark.parametrize('play', [True, False])
def test_recapture_and_gameplay_evidence(app, game, play):
    w = game.window
    recorder = w.history_recorder
    context = recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    before = w.solver_controller.current_result.evidence
    if play:
        w.gameplay_controller.start()
    else:
        w.actions['recapture_analyze'].trigger()
    wait_for_gameplay(w)
    after = w.solver_controller.current_result.evidence
    execution = recorder.repository.store.children(context.id)[-1]
    for role, expected in ([('before', before), ('after', after)] if play else [(None, after)]):
        assert w.history_panel.select_record((execution.id, role) if role else execution.id)
        presentation = w.history_viewer.presentation
        w.result_tree.setCurrentItem(items(w)['components', None])
        assert presentation.resolve(presentation.selected) is expected
        assert presentation.sections(execution.id)[-1].title == 'Constraint components'
    w.clear_history()


def test_multiple_games_and_nonzero_grid(app, game, monkeypatch):
    w = game.window
    first, second = board(), board(offset=6)
    for prediction in (first, second):
        prediction.extraction_valid[:] = True
        prediction.visible_predictions[:] = game.initial.board.visible_predictions
    result = grids_result(first, second)
    w.recognition_controller.accept_result(result)
    selection = w.session.selection
    for grid, prediction in zip(result.grids, (first, second), strict=True):
        publish(selection, recognition(w.session.frame.image, result, grid, prediction))
    owner = selection.snapshot.geometry_id(1)
    selection.select(owner)
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    groups = explorer_items(selection.snapshot, selection)
    grids = [item for group in groups for item in group.children if item.label == 'Grid']
    assert len(grids) == 2
    assert [item.identity.kind for item in grids[0].children] == ['geometry', 'cell']
    assert [item.identity.kind for item in grids[1].children] == ['geometry', 'cell', 'solver']
    component = grids[1].children[-1].children[0].children[0]
    w.result_tree.setCurrentItem(items(w)['component', 0])
    assert selection.selected == component.identity and selection.geometry_id() == owner
    assert w.visualization_state.scope.grids == frozenset({1})
    assert min(rect.left() for rect, _, _ in w.component_layers.overlay.variables) >= second.x_edges[0]
    assert selection.snapshot.resolve(replace(component.identity, index=0)) is None
    execution, = w.history_recorder.repository.store.children(context.id)
    assert w.history_panel.select_record(execution.id)
    historical = w.history_viewer.presentation
    w.result_tree.setCurrentItem(items(w)['component', 0])
    assert historical.selected.index == 1
    assert historical.resolve(historical.selected) is w.solver_controller.result_for(owner).evidence
    w.inspector_controller.analysis_button.click()
    explanation = w.analysis_window
    assert 'Game 2 · Grid · Detection index 1 (zero-based)' in explanation.header.toPlainText()
    assert explanation.preview.board is second
    explanation.navigation.setCurrentRow(2)
    explanation.equation_table.selectRow(0)
    explanation.preview.zoom_in()
    transform = explanation.preview.viewer.transform
    w.history_panel.return_to_live()
    assert explanation.history
    w.inspector_controller.analysis_button.click()
    assert not explanation.history and 'Live · retained analysis' in explanation.header.toPlainText()
    assert explanation.navigation.currentRow() == 2 and explanation.constraint is not None
    assert explanation.preview.viewer.transform == transform
    assert w.history_panel.select_record(execution.id)
    w.result_tree.setCurrentItem(items(w)['component', 0])
    w.inspector_controller.analysis_button.click()
    assert explanation.history and explanation.preview.viewer.transform == transform
    w.history_panel.return_to_live()
    monkeypatch.setattr(w.pipeline, 'recognize_cells',
                        lambda image, result, grid: recognition(image, result, grid, second))
    w.actions['recapture_analyze'].trigger()
    wait_for_gameplay(w)
    assert not game.warnings
    carried = w.solver_controller.current_result.evidence
    assert carried.cell.original_detection_index == carried.cell.geometry_index == 1
    assert carried.cell.detection_index == 0
    recapture = w.history_recorder.repository.store.children(context.id)[-1]
    assert w.history_panel.select_record(recapture.id)
    historical = w.history_viewer.presentation
    w.result_tree.setCurrentItem(items(w)['components', None])
    assert historical.selected.index == 0
    assert historical.resolve(historical.selected) is carried
    w.result_tree.setCurrentItem(items(w)['component', 0])
    w.inspector_controller.analysis_button.click()
    assert explanation.data.evidence is carried and explanation.preview.board is second
    assert 'Detection index 0 (zero-based) · Original detection index 1 (zero-based)' in explanation.header.toPlainText()
    assert np.array_equal(np.asarray(explanation.preview.viewer.source_image)[..., :3], carried.cell.source.image)
    w.history_panel.return_to_live()
    assert explanation.history
    w.clear_history()
    assert explanation.data is None
    selection.clear_cell_result(selection.geometry_id())
    w.refresh_selection()
    assert ('solver', None) not in items(w) and w.component_layers.overlay is None


def test_edit_disabled_group_and_restore(app, game):
    w = game.window
    w.solver_controller.run()
    deliver(app, w.operations)
    layers = w.component_layers
    tree = items(w)
    w.solver_overlay.click()
    w.result_tree.setCurrentItem(tree['component', 0])
    layers.group.setChecked(False)
    assert not layers.group.isChecked()
    w.result_tree.setCurrentItem(tree['cell', None])
    assert not layers.group.isEnabled() and not w.solver_overlay.isChecked()
    w.result_tree.setCurrentItem(tree['component', 0])
    assert not layers.group.isChecked()
    for child in (layers.variables, layers.clues, layers.names, layers.opacity):
        assert child.isEnabled()
    layers.variables.click()
    layers.clues.click()
    layers.names.click()
    layers.opacity.setValue(0)
    assert layers.overlay is None
    assert not layers.sync(w.session.selection.snapshot, w.session.selection.selected, True)
    w.solver_overlay.click()
    layers.group.setChecked(True)
    prepared = layers.overlay
    assert prepared is not None
    layers.group.setChecked(False)
    layers.group.setChecked(True)
    assert layers.overlay is prepared
    assert not any(c.isChecked() for c in (layers.variables, layers.clues, layers.names))
    assert w.solver_overlay.isChecked()
    w.result_tree.setCurrentItem(tree['components', None])
    assert not layers.names.isChecked() and w.solver_overlay.isChecked()
    w.result_tree.setCurrentItem(tree['solver', None])
    assert not w.solver_overlay.isChecked() and not layers.group.isEnabled()
    w.result_tree.setCurrentItem(tree['component', 0])
    assert w.solver_overlay.isChecked() and layers.opacity.value() == 0
    assert w.restore_layers_button.isEnabled()
    w.restore_layers_button.click()
    assert layers.group.isChecked() and not w.solver_overlay.isChecked()
    assert all(c.isChecked() for c in (layers.variables, layers.clues, layers.names))
    assert layers.opacity.value() == 35
    assert not any(k.startswith('layers/component') for k in w.app_settings.allKeys())
    assert not w.restore_layers_button.isEnabled()
    w.result_tree.setCurrentItem(tree['solver', None])
    assert w.solver_overlay.isChecked()
    w.solver_overlay.click()
    w.result_tree.setCurrentItem(tree['component', 0])
    assert w.restore_layers_button.isEnabled()
    layers.names.click()
    layers.names.click()
    assert not w.app_settings.contains('layers/components/names')
    assert w.restore_layers_button.isEnabled()


def test_global_overlay_switch_and_prepared_geometry(app, game):
    w = game.window
    w.solver_controller.run()
    deliver(app, w.operations)
    w.result_tree.setCurrentItem(items(w)['component', 0])
    for control in w.layer_widgets.values():
        control.setChecked(False)
    w.canvas.minimap.set_enabled(False)
    w.show()
    app.processEvents()
    w.canvas.set_magnification(20)
    prepared = w.component_layers.overlay
    shown = w.canvas.grab().toImage()
    w.show_overlays.click()
    hidden = w.canvas.grab().toImage()
    assert hidden != shown
    w.show_overlays.click()
    assert w.canvas.grab().toImage() == shown
    w.component_layers.group.setChecked(False)
    assert w.canvas.grab().toImage() == hidden
    w.component_layers.opacity.setValue(0)
    w.component_layers.group.setChecked(True)
    assert w.canvas.grab().toImage() != hidden
    assert w.component_layers.overlay is prepared


def test_replaced_evidence_released(app, game):
    w = game.window
    w.solver_controller.run()
    deliver(app, w.operations)
    w.clear_history()
    w.result_tree.setCurrentItem(items(w)['component', 0])
    owner = w.session.selection.geometry_id()
    controller = w.solver_controller
    old_ref = weakref.ref(controller.current_result.evidence)
    controller._results[owner] = replace(controller.current_result, evidence=replace(old_ref()))
    w.refresh_selection()
    gc.collect()
    assert old_ref() is None
    assert w.component_layers.overlay is None


def test_history_restore_defaults_resets_saved_solver(app, game):
    w = game.window
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    execution, = w.history_recorder.repository.store.children(context.id)
    w.solver_overlay.click()
    w.result_tree.setCurrentItem(items(w)['component', 0])
    assert w.history_panel.select_record(execution.id)
    w.result_tree.setCurrentItem(items(w)['component', 0])
    w.solver_overlay.click()
    w.restore_layers_button.click()
    w.history_panel.return_to_live()
    assert not w.solver_overlay.isChecked()
    w.result_tree.setCurrentItem(items(w)['solver', None])
    assert w.solver_overlay.isChecked()
