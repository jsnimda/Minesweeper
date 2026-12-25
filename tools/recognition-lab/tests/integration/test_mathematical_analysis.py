import gc
import weakref
from dataclasses import replace
from fractions import Fraction
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import skia
import pytest
from PySide6.QtCore import QCoreApplication, QEvent, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import isValid

from minesweeper.solver.analysis import (AnalysisMethod, AnalysisMode, AnalysisStatus, BoardAnalysis,
                                         Consistency, CountingStatistics, GlobalWeighting, analyze_board)
from minesweeper.solver.board import Board
from minesweeper.solver.components import Component
from minesweeper.solver.constraints import Constraint
from minesweeper.solver.model_counting import ModelCountStatus, ModelCounts
from recognition_lab.inspection.analysis_math import ComponentMath, exact
from recognition_lab.inspection.analysis_window import AnalysisWindow, Histogram
from recognition_lab.solver_evidence import GlobalMineCount, SolverEvidence, SolverSettings
from tests.integration.test_capture_continuation import window
from tests.integration.test_component_inspection import items
from tests.integration.test_gameplay_workflow import game, wait_for_gameplay
from tests.support.cells import board
from tests.support.operations import deliver


def fixture(total=2):
    logical = Board([[-1, -1, -1], [1, 0, 1], [-1, -1, -1]], total)
    method = AnalysisMethod.GLOBAL_PROBABILITY if total else AnalysisMethod.LOCAL_PROBABILITY
    analysis = BoardAnalysis((), (), (), AnalysisStatus.COMPLETE, Consistency.CONSISTENT, (), 8, 0, (),
                             mode=AnalysisMode.PROBABILITY, method=method)
    component = Component(((0, 0), (0, 1), (0, 2)), (
        Constraint((1, 0), frozenset({(0, 0), (0, 1)}), 1),
        Constraint((1, 2), frozenset({(0, 1), (0, 2)}), 1)))
    count = CountingStatistics(component.variables, ModelCountStatus.COMPLETE, 8, 0, component.constraints,
                    counts=ModelCounts(2, ((1, 1), (2, 1)), (
                        ((0, 0), ((2, 1),)), ((0, 1), ((1, 1),)), ((0, 2), ((2, 1),)))),
                    model_total=2, outside_weights=((1, 5), (2, 1)) if total else None)
    g = GlobalWeighting(2, 0, 0, 2, 5, 6, 1) if total else None
    probabilities = tuple(zip(component.variables, [Fraction(1, 6), Fraction(5, 6), Fraction(1, 6)]
                              if total else [Fraction(1, 2)] * 3))
    analysis = replace(analysis, partition=(component,), counting=(count,), components=(),
                       global_weighting=g, probabilities=probabilities, safe=(), mines=())
    cell = SimpleNamespace(board=board(), source=SimpleNamespace(image=np.zeros((10, 9, 3), np.uint8)))
    return SolverEvidence(logical, analysis, cell, SolverSettings(), GlobalMineCount(None, total=total))


def test_arithmetic():
    data = ComponentMath(fixture(), 0)
    assert data.weight_rows == [('1', '1', '5', '5'), ('2', '1', '1', '1')]
    assert '1 / 6 = 1/6' in data.weighting()
    for cell, numerator in zip(data.cells, (1, 5, 1)):
        rows, local, conclusion = data.selected(cell)
        assert [r[2] for r in rows] == (['0', '1'] if numerator == 1 else ['1', '0'])
        assert '1 / 2 = 1/2' in local
        assert f'{numerator} / 6 = {numerator}/6' in conclusion
    local = ComponentMath(fixture(None), 0)
    assert 'Unknown mine total' in local.weighting()
    assert '1 / 2 = 1/2' in local.selected((0, 0))[2]


def test_large_board():
    cells = [[-1] * 10 for _ in range(10)]
    cells[4][4] = 7
    logical = Board(cells, 10)
    analysis = analyze_board(logical, mode=AnalysisMode.PROBABILITY)
    data = ComponentMath(SolverEvidence(logical, analysis, None, SolverSettings(), GlobalMineCount(10)), 0)
    assert len(data.cells) == 8
    assert data.weight_rows == [('7', '8', '121485', '971880')]
    assert '32040 / 971880 = 3/91' in data.weighting()
    assert '7/8' in data.selected(data.cells[0])[2]


def test_missing_and_zero():
    value = fixture()
    analysis = value.analysis
    count, = analysis.counting
    g = analysis.global_weighting
    for z in (None, 0, 6):
        record = replace(g, normalization=z, unconstrained_numerator=0)
        data = ComponentMath(replace(value, analysis=replace(analysis, global_weighting=record)), 0)
        assert f'Z = {exact(z)}' in data.weighting()
        assert ('0 / 6 = 0' in data.weighting()) == (z == 6)
    record = replace(g, unconstrained_count=0)
    assert 'Not applicable' in ComponentMath(replace(value, analysis=replace(analysis, global_weighting=record)), 0).weighting()
    for status in (ModelCountStatus.BUDGET_EXHAUSTED, ModelCountStatus.CONTRADICTORY):
        changed = replace(count, status=status, counts=None, model_total=None)
        data = ComponentMath(replace(value, analysis=replace(analysis, counting=(changed,))), 0)
        assert 'unavailable' in data.selected((0, 0))[2]
    data = ComponentMath(replace(value, analysis=replace(analysis, counting=(), global_weighting=None)), 0)
    assert 'Not searched' in data.counting_summary()
    assert 'Known mine total' in data.weighting()


def test_sparse_reduced_and_large_numbers(app):
    value = fixture()
    analysis = value.analysis
    count, = analysis.counting
    a, b, c = count.variables
    constraint = Constraint((1, 2), frozenset((a, c)), 1)
    count = replace(count, variables=(a, c), constraints=(constraint,), outside_weights=((1, 0), (2, 2**80)),
                    counts=replace(count.counts, cell_mine_counts=((a, ()), (c, ((2, 1),)))))
    data = ComponentMath(replace(value, analysis=replace(analysis, counting=(count,))), 0)
    assert next(data.equations(count.constraints))[0] == 'A + C = 1'
    assert data.selected(a)[0][0][-1] == '0'
    assert data.selected(b)[0][0][-1] == 'Unavailable'
    assert data.weight_rows[0][-1] == '0' and data.weight_rows[1][-1] == str(2**80)
    assert exact(2**30000) == hex(2**30000)
    assert Histogram(((1, 2**30000), (2, 1))).heights == (1000, 0)


def test_window(app, widget_parent):
    win = AnalysisWindow(widget_parent)
    value = fixture()
    ref = weakref.ref(value)
    win.open_component(value, 0, 'Live', False)
    app.processEvents()
    assert win.navigation.currentRow() == 0
    preview = win.preview
    preview.zoom_in()
    transform = preview.viewer.transform
    win.navigation.setCurrentRow(2)
    win.equation_table.selectRow(1)
    assert set(preview.selected) == {(0, 1), (0, 2), (1, 2)}
    win.equation_table.copy_row()
    assert app.clipboard().text().startswith('B + C = 1')
    preview.clicked(transform.to_viewport(4.5, 2))
    assert win.variable == (0, 1)
    preview.clicked(transform.to_viewport(4.5, 4))
    assert win.variable == (0, 1)
    for i in range(7):
        win.navigation.setCurrentRow(i)
        app.processEvents()
        assert preview.viewer.transform == transform
    win.open_component(value, 0, 'Live', False)
    assert win.navigation.currentRow() == 6 and win.preview is preview
    old_content = win.content
    win.open_component(replace(value), 0, 'Live', False)
    del value
    gc.collect()
    assert ref() is None and preview.viewer.image is None
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    assert not isValid(old_content)
    assert win.navigation.currentRow() == 0
    ref = weakref.ref(win.data.evidence)
    win.close()
    gc.collect()
    assert ref() is None


def test_live_history(app, game, monkeypatch):
    w = game.window
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    action = w.inspector_controller.analysis_button
    w.result_tree.setCurrentItem(items(w)['components', None])
    assert action.isHidden()
    w.result_tree.setCurrentItem(items(w)['component', 0])
    assert not action.isHidden()
    selected = w.session.selection.selected
    settings = w.solver_controller.settings()
    history = w.history_recorder.repository.store.children(context.id)
    roots = tuple(w.performance_panel._roots)
    viewport = w.canvas.transform
    def unexpected(*args, **kwargs):
        pytest.fail('Unexpected execution from mathematical analysis')
    with monkeypatch.context() as patch:
        patch.setattr(w.solver_controller, 'run', unexpected)
        patch.setattr(w.pipeline, 'recognize_cells', unexpected)
        patch.setattr(w.gameplay_controller, 'start', unexpected)
        action.click()
        win = w.analysis_window
        win.navigation.setCurrentRow(2)
        win.equation_table.selectRow(0)
        win.preview.zoom_in()
        win.preview.fit()
        win.navigation.setCurrentRow(6)
        win.select_variable(win.data.cells[-1])
        win.close()
    assert w.session.selection.selected == selected and w.canvas.transform == viewport
    assert settings == w.solver_controller.settings()
    assert history == w.history_recorder.repository.store.children(context.id)
    assert roots == tuple(w.performance_panel._roots)
    assert not game.capture and not game.mouse.clicks and not w.operations.active
    action.click()
    win = w.analysis_window
    live = w.solver_controller.current_result.evidence
    assert win.data.evidence is live and not win.history
    viewport = w.canvas.transform
    win.preview.zoom_in()
    assert w.canvas.transform == viewport
    w.result_tree.setCurrentItem(items(w)['components', None])
    assert action.isHidden() and win.data.evidence is live
    w.solver_controller.run()
    deliver(app, w.operations)
    assert win.data.evidence is live
    w.session.selection.selected = selected
    action.click()
    assert action.isHidden() and win.data.evidence is live
    w.session.selection.selected = None
    old, new = w.history_recorder.repository.store.children(context.id)
    assert w.history_panel.select_record(old.id)
    w.result_tree.setCurrentItem(items(w)['component', 0])
    action.click()
    assert win.history and win.data.evidence is w.history_viewer.solver.evidence
    assert win.preview.board is win.data.evidence.cell.board
    win.navigation.setCurrentRow(4)
    win.select_variable(win.data.cells[-1])
    win.preview.zoom_in()
    saved = win.preview.viewer.transform
    action.click()
    assert win.navigation.currentRow() == 4 and win.variable == win.data.cells[-1]
    assert win.preview.viewer.transform == saved
    w.clear_history()
    assert win.data is None
    w.result_tree.setCurrentItem(items(w)['component', 0])
    action.click()
    w.clear_history()
    assert win.data.evidence is w.solver_controller.current_result.evidence
    w.close()
    assert win.data is None


@pytest.mark.parametrize('play', [True, False])
def test_history_roles(app, game, play, monkeypatch):
    w = game.window
    context = w.history_recorder.record_capture(w.session.frame, region=False)
    w.solver_controller.run()
    deliver(app, w.operations)
    before = w.solver_controller.current_result.evidence
    if play:
        from tests.support.cells import recognition
        monkeypatch.setattr(w.pipeline, 'recognize_cells',
                            lambda image, result, grid: recognition(image, result, grid, game.initial.board))
        w.gameplay_controller.start()
    else:
        w.actions['recapture_analyze'].trigger()
    wait_for_gameplay(w)
    after = w.solver_controller.current_result.evidence
    execution = w.history_recorder.repository.store.children(context.id)[-1]
    for role, expected in ([('before', before), ('after', after)] if play else [(None, after)]):
        assert w.history_panel.select_record((execution.id, role) if role else execution.id)
        w.result_tree.setCurrentItem(items(w)['component', 0])
        w.inspector_controller.analysis_button.click()
        win = w.analysis_window
        assert win.data.evidence is expected
        if role:
            assert role.title() in win.header.toPlainText()
        assert np.array_equal(np.asarray(win.preview.viewer.source_image)[..., :3], expected.cell.source.image)
    w.clear_history()


def test_scale(app, widget_parent):
    value = fixture()
    cells = tuple(np.ndindex(60, 100))
    component = Component(cells, (Constraint((0, 0), frozenset(cells), 1),))
    analysis = replace(value.analysis, partition=(component,), counting=(), probabilities=None)
    large = replace(value, analysis=analysis, cell=None)
    win = AnalysisWindow(widget_parent)
    for evidence in (value, large):
        start = perf_counter()
        win.open_component(evidence, 0, 'Live', False)
        app.processEvents()
        opened = perf_counter()
        for i in range(7):
            win.navigation.setCurrentRow(i)
        win.select_variable(win.data.cells[-1])
        app.processEvents()
        end = perf_counter()
        print(len(win.data.cells), len(win.findChildren(QWidget)), opened-start, end-opened)
        assert len(win.findChildren(QWidget)) < 250
        assert win.variable_table.model().rowCount() == len(win.data.cells)
        win.close()
        app.processEvents()


def test_partition_index_and_mixed_status():
    value = fixture()
    analysis = value.analysis
    first = Component(((2, 0),), ())
    count, = analysis.counting
    completed = replace(count, partition_index=1)
    exhausted = replace(count, partition_index=0, status=ModelCountStatus.BUDGET_EXHAUSTED,
                        variables=first.variables, counts=None, model_total=None, outside_weights=None)
    changed = replace(analysis, partition=(first, *analysis.partition), counting=(completed, exhausted),
                      global_weighting=None, probabilities=None, status=AnalysisStatus.BUDGET_EXHAUSTED)
    value = replace(value, analysis=changed)
    assert 'budget exhausted' in ComponentMath(value, 0).counting_summary()
    data = ComponentMath(value, 1)
    assert data.count is completed
    assert '1/2' in data.selected((0, 0))[1]
    assert 'Global derivation unavailable' in data.selected((0, 0))[2]


def test_contradictions_and_near_certainty():
    value = fixture()
    analysis = value.analysis
    count, = analysis.counting
    empty = replace(count, status=ModelCountStatus.CONTRADICTORY, model_total=0,
                    counts=ModelCounts(0, (), ()), outside_weights=None)
    changed = replace(analysis, counting=(empty,), consistency=Consistency.CONTRADICTORY,
                      status=AnalysisStatus.CONTRADICTORY, probabilities=None, global_weighting=None)
    data = ComponentMath(replace(value, analysis=changed), 0)
    assert 'contradictory' in data.counting_summary() and data.counts.total == 0
    assert 'unavailable' in data.selected((0, 0))[2]
    changed = replace(changed, counting=(count,), global_weighting=replace(analysis.global_weighting, normalization=0))
    data = ComponentMath(replace(value, analysis=changed), 0)
    assert 'complete' in data.counting_summary() and 'No compatible arrangement' in data.weighting()
    values = (Fraction(1, 10**10), Fraction(1) - Fraction(1, 10**10), Fraction(1))
    changed = replace(analysis, probabilities=tuple(zip(count.variables, values)))
    data = ComponentMath(replace(value, analysis=changed), 0)
    assert [row[5] for row in data.variable_rows] == ['<0.01%', '>99.99%', '100.00%']
    assert 'Inconsistent evidence' in data.selected((0, 0))[2]


def test_long_equation_and_missing_preview(app, widget_parent):
    value = fixture()
    cells = tuple((0, i) for i in range(100))
    constraints = (Constraint((1, 0), frozenset(cells), 2), Constraint((1, 2), frozenset(cells), 2),
                   Constraint((1, 1), frozenset(), 1))
    component = Component(cells, constraints)
    analysis = replace(value.analysis, partition=(component,), counting=(), probabilities=None)
    win = AnalysisWindow(widget_parent)
    win.open_component(replace(value, analysis=analysis, cell=None), 0, 'Live', False)
    assert win.preview.viewer.image is None
    win.navigation.setCurrentRow(2)
    win.equation_table.selectRow(0)
    win.equation_table.copy_row()
    equation = win.equation_detail.toPlainText()
    assert 'Z + AA + AB' in equation and app.clipboard().text().startswith(equation)
    assert win.equations[0][1][0] == equation and win.equations[0][1][1] != win.equations[0][0][1]
    assert win.equations[0][2][0] == '0 = 1'
    win.constraint_mode.setCurrentIndex(1)
    assert 'not searched' in win.constraint_note.text()
    win.close()


def test_origin_and_selection(app, widget_parent, monkeypatch):
    value = fixture()
    win = AnalysisWindow(widget_parent)
    win.open_component(value, 0, 'Live', False)
    win.navigation.setCurrentRow(2)
    win.equation_table.selectRow(0)
    preview = win.preview
    preview.zoom_in()
    transform = preview.viewer.transform
    for context, historical in [('History · Before', True), ('History · After', True), ('Live', False)]:
        win.open_component(value, 0, context, historical)
        assert win.header.toPlainText().startswith(context) and win.history == historical
        assert win.preview is preview and preview.viewer.transform == transform
        assert win.navigation.currentRow() == 2 and win.constraint is not None
    win.equation_table.clearSelection()
    assert win.constraint is None and preview.selected == ((0, 0),)
    win.navigation.setCurrentRow(1)
    for query, cell in [('b', (0, 1)), ('(0,2)', (0, 2)), ('invalid', (0, 2))]:
        win.selector.setEditText(query)
        QTest.keyClick(win.selector.lineEdit(), Qt.Key_Return)
        assert win.variable == cell and win.selector.currentText() == win.selector.itemText(win.data.rows[cell])
        assert win.conclusion_table.currentIndex().row() == win.data.rows[cell]
    with monkeypatch.context() as patch:
        patch.setattr(win.data, 'selected', lambda _: pytest.fail('Repeated arithmetic'))
        win.select_variable(win.variable)
    ref = weakref.ref(value)
    del value
    QTest.keyClick(win, Qt.Key_Escape)
    gc.collect()
    assert ref() is None and win.data is None and not win.isVisible()


def test_preview_interaction_and_rendering(app, widget_parent):
    win = AnalysisWindow(widget_parent)
    win.open_component(fixture(), 0, 'Live', False)
    app.processEvents()
    preview = win.preview
    viewer = preview.viewer
    initial = viewer.transform
    left, top = initial.to_viewport(*preview.bounds[:2])
    right, bottom = initial.to_viewport(*preview.bounds[2:])
    assert 0 < left < right < viewer.width() and 0 < top < bottom < viewer.height()

    def event(kind, point, button, held):
        pos = QPointF(*point)
        QApplication.sendEvent(viewer, QMouseEvent(kind, pos, pos, button, held, Qt.NoModifier))

    def gesture(start, end=None):
        event(QEvent.MouseButtonPress, start, Qt.LeftButton, Qt.LeftButton)
        if end:
            event(QEvent.MouseMove, end, Qt.NoButton, Qt.LeftButton)
        event(QEvent.MouseButtonRelease, end or start, Qt.LeftButton, Qt.NoButton)

    def point(x, y):
        return viewer.transform.to_viewport(x, y)

    gesture(point(5, 2))
    assert win.variable == (0, 1)
    gesture(point(3, 5))
    gesture(point(6, 5))
    assert win.variable == (0, 1)
    preview.zoom_in()
    for start, end in [((3, 2), (5, 2)), ((6, 5), (3, 2))]:
        before = viewer.transform
        gesture(point(*start), point(*end))
        assert viewer.transform != before and win.variable == (0, 1)
    gesture(point(3, 2))
    assert win.variable == (0, 0)
    preview.fit()
    assert viewer.transform == initial

    def render():
        surface = skia.Surface(200, 200)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorBLACK)
        canvas.scale(20, 20)
        preview.draw(canvas, 20, 1)
        return surface.makeImageSnapshot().toarray()

    win.navigation.setCurrentRow(2)
    plain = render()
    win.equation_table.selectRow(1)
    selected = render()
    assert np.any(plain[30:65, 90:165] != selected[30:65, 90:165])
    assert np.any(plain[65:175, 165:180] != selected[65:175, 165:180])
    assert np.array_equal(plain[65:175, 90:165], selected[65:175, 90:165])
    assert np.array_equal(plain[:, 180:], selected[:, 180:])
    win.close()


def test_counted_preview_assessment(app, widget_parent):
    # Synthetic retained presentation data, without a solver search.
    value = fixture()
    cells = tuple(np.ndindex(30, 40))
    constraints = tuple(Constraint((30, col), frozenset((r, col) for r in range(30)), 15)
                        for col in range(40))
    component = Component(cells, constraints)
    buckets = ((600, 1200), (601, 1200), (602, 1200))
    tallies = tuple((cell, ((600, 600), (601, 601), (602, 602))) for cell in cells)
    counts = ModelCounts(3600, buckets, tallies)
    count = CountingStatistics(cells, ModelCountStatus.COMPLETE, 20, 0, constraints, 3600,
                               counts, ((600, 3), (601, 2), (602, 1)))
    analysis = replace(value.analysis, partition=(component,), counting=(count,),
                       probabilities=tuple((cell, Fraction(3604, 7200)) for cell in cells),
                       global_weighting=GlobalWeighting(602, 0, 0, 602, 2, 7200, 2400))
    geometry = SimpleNamespace(rows=31, columns=40, x_edges=np.arange(41) * 15.5 + .25,
                               y_edges=np.arange(32) * 12.5 + .5)
    source = SimpleNamespace(image=np.zeros((400, 640, 3), np.uint8))
    evidence = replace(value, analysis=analysis, cell=SimpleNamespace(source=source, board=geometry))
    win = AnalysisWindow(widget_parent)
    for _ in range(3):
        start = perf_counter()
        win.open_component(evidence, 0, 'Live', False)
        app.processEvents()
        opened = perf_counter()
        prepared = win.preview.viewer.image
        win.navigation.setCurrentRow(4)
        app.processEvents()
        begin = perf_counter()
        for cell in cells[::60]:
            win.select_variable(cell)
            app.processEvents()
        updates = (perf_counter() - begin) / 20
        begin = perf_counter()
        for i in range(7):
            win.navigation.setCurrentRow(i)
            app.processEvents()
        pages = perf_counter() - begin
        print('assessment', opened-start, updates, pages, len(win.findChildren(QWidget)))
        assert win.preview.viewer.image is prepared
        assert win.tally_table.model().rowCount() == 3
        assert 'Inconsistent' not in win.conclusion.toPlainText()
        assert win.variable_table.model().rowCount() == 1200
        win.close()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
