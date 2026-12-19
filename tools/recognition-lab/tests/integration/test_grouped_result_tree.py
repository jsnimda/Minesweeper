from types import SimpleNamespace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QTreeWidget

from recognition_lab.inspection.explorer import explorer_items
from recognition_lab.inspection.result_tree_controller import ResultTreeController
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, NumericFailure, RecognitionResult
from recognition_lab.recognition.state import RecognitionSelection


def d(name, box):
    return Detection(name, .9, box)


def game(x, region=True, reset=True):
    items = [d('game_content', (x + 2, 2, x + 98, 98)),
             d('grid', (x + 5, 30, x + 95, 95)),
             d('mine_counter', (x + 5, 5, x + 20, 20)),
             d('timer', (x + 80, 5, x + 95, 20))]
    if region:
        items.insert(0, d('game_region', (x, 0, x + 100, 100)))
    if reset:
        items.append(d('reset_button', (x + 45, 5, x + 55, 20)))
    return items


def flatten(items):
    for item in items:
        yield item
        yield from flatten(item.children)


def test_interleaved_groups_missing_reset_and_duplicates():
    boards = [game(0), game(90, reset=False), game(200, region=False)]
    boards[0].append(d('timer', (70, 6, 80, 19)))
    detections = [boards[j][i] for i in range(7) for j in (2, 1, 0) if i < len(boards[j])]
    state = RecognitionSelection(); state.replace(RecognitionResult(detections))
    groups = explorer_items(state.snapshot)
    assert [g.label for g in groups] == ['Game 1', 'Game 2', 'Game 3']
    assert [x.label for x in groups[0].children] == ['Game Region', 'Game Content', 'Grid', 'Mine Counter', 'Timer 1', 'Timer 2', 'Reset Button']
    assert 'Reset Button' not in [x.label for x in groups[1].children]
    assert any(x.label == 'Reset Button' and detections[x.identity.index] is boards[2][-1] for x in groups[2].children)
    indices = [x.identity.index for x in flatten(groups) if x.identity.kind == 'detection']
    assert sorted(indices) == list(range(len(detections)))


def test_unassociated_geometry_and_orphan_are_preserved():
    detections = [d('game_region', (0, 0, 100, 100)), d('game_region', (0, 0, 100, 100)),
                  d('grid', (10, 20, 90, 90)), d('timer', (200, 0, 210, 10))]
    compact = SimpleNamespace(final_lattice=object(), candidate_geometry=None, accepted=False)
    grids = [GeometryResult(2, Crop((10, 20, 90, 90), False), compact),
             GeometryResult(99, Crop((0, 0, 1, 1), False), None)]
    state = RecognitionSelection(); state.replace(RecognitionResult(detections, grids))
    groups = explorer_items(state.snapshot)
    assert [x.label for x in groups] == ['Game 1', 'Game 2', 'Unassociated detections', 'Geometry result (unassociated)']
    grid = next(x for x in groups[2].children if x.identity.index == 2)
    assert grid.children[0].identity == state.snapshot.geometry_id(0)
    assert [x.label for x in grid.children[0].children] == ['Fitted lattice', 'Validation']
    assert sum(x.identity.kind == 'geometry' for x in flatten(groups)) == 2


def test_no_anchors_and_empty():
    state = RecognitionSelection(); state.replace(RecognitionResult([d('timer', (0, 0, 10, 10))]))
    assert explorer_items(state.snapshot)[0].label == 'Unassociated detections'
    state.replace(RecognitionResult())
    assert explorer_items(state.snapshot) == ()


def test_selection_expansion_refresh_and_numeric():
    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    state = RecognitionSelection(); ds = game(0); state.replace(RecognitionResult(ds))
    calls = []; controller = ResultTreeController(tree, state, lambda: calls.append(state.selected), lambda x: None)
    controller.rebuild()
    group = tree.topLevelItem(0)
    assert group.isExpanded() and not group.child(0).isExpanded()
    tree.setCurrentItem(group)
    assert state.selected is None and state.detection() is None
    timer_index = next(i for i, x in enumerate(ds) if x.name == 'timer')
    timer = next(group.child(i) for i in range(group.childCount()) if group.child(i).text(0) == 'Timer')
    tree.setCurrentItem(timer)
    assert state.detection_index() == timer_index and state.detection() is ds[timer_index]
    group.setExpanded(False)
    state.numeric_results[timer_index] = NumericFailure(ds[timer_index], 'error', 'details')
    controller.rebuild()
    group = tree.topLevelItem(0); timer = tree.currentItem()
    assert timer.data(0, Qt.ItemDataRole.UserRole) == state.snapshot.detection_id(timer_index)
    assert timer.child(0).text(0) == 'Numeric result'
    tree.setCurrentItem(timer.child(0))
    assert state.detection() is ds[timer_index]
    state.numeric_results.clear(); controller.rebuild()
    assert state.selected is None
    state.replace(RecognitionResult([d('timer', (0, 0, 1, 1))])); controller.rebuild()
    assert tree.topLevelItem(0).text(0) == 'Unassociated detections'
    tree.close(); app.processEvents()


def test_cell_result_uses_exact_geometry_identity(monkeypatch):
    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    ds = game(0) + game(200)
    indices = [i for i, value in enumerate(ds) if value.name == 'grid']
    grids = [GeometryResult(i, Crop((0, 0, 1, 1), False), None) for i in indices]
    state = RecognitionSelection(); state.replace(RecognitionResult(ds, grids))
    import numpy as np
    value = SimpleNamespace(board=SimpleNamespace(extraction_valid=np.ones((1, 1), dtype=bool)))
    monkeypatch.setattr(state, 'cell_results', lambda: ((state.snapshot.geometry_id(1), value),))
    monkeypatch.setattr(state, 'cell_result_for', lambda identity: value if identity == state.snapshot.geometry_id(1) else None)
    controller = ResultTreeController(tree, state, lambda: None, lambda _: None)
    controller.rebuild()
    first = tree.topLevelItem(0).child(2)
    second = tree.topLevelItem(1).child(2)
    assert [first.child(i).text(0) for i in range(first.childCount())] == ['Geometry result']
    assert [second.child(i).text(0) for i in range(second.childCount())] == ['Geometry result', 'Cell recognition']
    identity = second.child(1).data(0, Qt.ItemDataRole.UserRole)
    assert state.snapshot.resolve(identity) is value
    assert state.snapshot.detection_index(identity) == indices[1]
    assert state.snapshot.grid(identity) is grids[1]
    tree.close(); app.processEvents()



def test_logical_tree_identity_refresh_and_no_selection(monkeypatch):
    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    state = RecognitionSelection()
    state.replace(RecognitionResult(game(0) + game(200) + [d('timer', (400, 0, 410, 10))]))
    controller = ResultTreeController(tree, state, lambda: None, lambda _: None)
    controller.rebuild()
    assert controller.current_identity() is None
    identities = []
    for i in range(3):
        item = tree.topLevelItem(i)
        tree.setCurrentItem(item)
        identity = controller.current_identity()
        identities.append(identity)
        assert identity.kind == ('unassociated' if i == 2 else 'game')
        assert state.selected is None and state.detection() is None and state.grid() is None
        assert state.snapshot.node(identity) is None
        controller.refresh()
        assert controller.current_identity() == identity and tree.currentItem() is item
    index = next(i for i, detection in enumerate(state.snapshot.result.detections) if detection.name == 'timer')
    state.numeric_results[index] = NumericFailure(state.snapshot.result.detections[index], 'failed', '')
    controller.refresh()
    assert controller.current_identity() == identities[-1] and state.selected is None
    assert len(set(identities)) == 3
    tree.setCurrentItem(None)
    assert controller.current_identity() is None
    tree.close(); app.processEvents()


def test_derived_resolution_lifecycle_without_tree(monkeypatch):
    ds = game(0)
    grid_index = next(i for i, item in enumerate(ds) if item.name == 'grid')
    timer_index = next(i for i, item in enumerate(ds) if item.name == 'timer')
    grid = GeometryResult(grid_index, Crop((0, 0, 1, 1), False), None)
    state = RecognitionSelection(); state.replace(RecognitionResult(ds, [grid]))
    snapshot = state.snapshot
    from recognition_lab.recognition.state import ResultId
    numeric_id = ResultId(snapshot.detection_id(timer_index).snapshot, 'numeric', timer_index)
    cell_id = ResultId(snapshot.geometry_id(0).snapshot, 'cell', 0)
    assert snapshot.node(numeric_id) is None and snapshot.node(cell_id) is None
    first = NumericFailure(ds[timer_index], 'first', '')
    second = NumericFailure(ds[timer_index], 'second', '')
    state.numeric_results[timer_index] = first
    assert snapshot.resolve(numeric_id) is first and snapshot.detection_index(numeric_id) == timer_index
    state.numeric_results[timer_index] = second
    assert snapshot.resolve(numeric_id) is second and snapshot.detection_index(numeric_id) == timer_index
    monkeypatch.setattr(state, '_eligible', lambda identity, value: value in ('cell 1', 'cell 2'))
    geom_id = snapshot.geometry_id(0)
    assert state.publish_cell_result(geom_id, 'cell 1')
    assert snapshot.resolve(cell_id) == 'cell 1' and snapshot.grid(cell_id) is grid
    assert snapshot.detection_index(cell_id) == grid_index
    assert state.publish_cell_result(geom_id, 'cell 2')
    assert snapshot.resolve(cell_id) == 'cell 2' and snapshot.grid(cell_id) is grid
    assert state.select(cell_id)
    state._selected_cell = (1, 1)
    state._cell_selection_owner = 'cell 2'
    state._refresh_owner = 'cell 2'
    state._refresh_cells = {(1, 1)}
    state.clear_cell_result(geom_id)
    assert state._selected_cell is None and not state._refresh_cells
    state.clear_numeric()
    assert snapshot.node(numeric_id) is None and snapshot.node(cell_id) is None
    assert snapshot.detection_index(numeric_id) is None and snapshot.detection_index(cell_id) is None


def test_refresh_skips_unchanged_and_clears_unavailable_selection(monkeypatch):
    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    state = RecognitionSelection(); ds = game(0); state.replace(RecognitionResult(ds))
    index = next(i for i, item in enumerate(ds) if item.name == 'timer')
    state.numeric_results[index] = NumericFailure(ds[index], 'first', '')
    controller = ResultTreeController(tree, state, lambda: None, lambda _: None)
    controller.rebuild()
    group = tree.topLevelItem(0)
    timer = next(group.child(i) for i in range(group.childCount()) if group.child(i).text(0) == 'Timer')
    timer.setExpanded(True)
    tree.setCurrentItem(timer.child(0))
    identity = controller.current_identity()
    rebuild = controller.rebuild
    calls = []
    def counted():
        calls.append(True)
        rebuild()
    monkeypatch.setattr(controller, 'rebuild', counted)
    controller.refresh(); controller.refresh()
    assert calls == [] and controller.current_identity() == identity and timer.isExpanded()
    state.numeric_results[index] = NumericFailure(ds[index], 'replacement', '')
    controller.refresh()
    assert len(calls) == 1 and state.resolve().error == 'replacement'
    assert controller.current_identity() == identity and tree.currentItem().parent().isExpanded()
    state.clear_numeric()
    assert state.snapshot.node(identity) is None
    controller.refresh()
    assert len(calls) == 2 and state.selected is None and controller.current_identity() is None
    tree.close(); app.processEvents()


def test_result_summaries_multiple_games_and_unassociated():
    import numpy as np
    from recognition_lab.recognition.results import NumericRecognition

    ds = game(0) + game(200) + [d('timer', (500, 0, 510, 10))]
    grid_indices = [i for i, item in enumerate(ds) if item.name == 'grid']
    grids = [GeometryResult(i, Crop((0, 0, 1, 1), False),
             SimpleNamespace(final_lattice=None, candidate_geometry=SimpleNamespace(rows=r, columns=c), accepted=accepted))
             for i, r, c, accepted in zip(grid_indices, (16, 9), (30, 9), (True, False))]
    state = RecognitionSelection(); state.replace(RecognitionResult(ds, grids))
    indices = [i for i, item in enumerate(ds) if item.name in ('mine_counter', 'timer')]
    for i, text in zip(indices, ('099', '042', '000', '-01', '')):
        state.numeric_results[i] = NumericRecognition(SimpleNamespace(text=text), None, state.snapshot.result,
            i, ds[i], Crop((0, 0, 1, 1), False), None, 1, '', None, '', '', 0)
    values = [SimpleNamespace(board=SimpleNamespace(extraction_valid=np.ones((16, 30), dtype=bool))),
              SimpleNamespace(board=SimpleNamespace(extraction_valid=np.array([[True, False], [True, True]])))]
    state.cell_result_for = lambda identity: values[identity.index]
    groups = explorer_items(state.snapshot, state)
    summaries = {item.identity: item.summary for item in flatten(groups)}
    assert [summaries[state.snapshot.geometry_id(i)] for i in range(2)] == ['16 × 30 · Accepted', '9 × 9 · Rejected']
    assert [item.summary for item in flatten(groups) if item.identity.kind == 'numeric'] == ['099', '042', '000', '-01', 'Empty prediction']
    assert [item.summary for item in flatten(groups) if item.identity.kind == 'cell'] == ['480 cells recognized', '3 cells recognized']
    assert [group.summary for group in groups] == ['6 detections', '6 detections', '1 detections']
    assert all(item.summary == 'Confidence 0.900' for item in flatten(groups) if item.identity.kind == 'detection')
    state.numeric_results[indices[0]] = NumericFailure(ds[indices[0]], 'error', '')
    del state.numeric_results[indices[1]]
    numeric = [item for item in flatten(explorer_items(state.snapshot, state)) if item.identity.kind == 'numeric']
    assert numeric[0].summary == 'Failed' and all(item.identity.index != indices[1] for item in numeric)


def test_summary_refresh_on_result_replacement(monkeypatch):
    import numpy as np
    from dataclasses import replace
    from recognition_lab.recognition.results import NumericRecognition

    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    ds = game(0); index = next(i for i, item in enumerate(ds) if item.name == 'timer')
    grid_index = next(i for i, item in enumerate(ds) if item.name == 'grid')
    state = RecognitionSelection(); state.replace(RecognitionResult(ds, [GeometryResult(grid_index, Crop((0, 0, 1, 1), False), None)]))
    numeric = NumericRecognition(SimpleNamespace(text='099'), None, state.snapshot.result, index, ds[index],
                                 Crop((0, 0, 1, 1), False), None, 1, '', None, '', '', 0)
    state.numeric_results[index] = numeric
    geom = state.snapshot.geometry_id(0)
    monkeypatch.setattr(state, '_eligible', lambda identity, value: True)
    first = SimpleNamespace(board=SimpleNamespace(extraction_valid=np.ones((2, 2), dtype=bool)))
    state.publish_cell_result(geom, first)
    controller = ResultTreeController(tree, state, lambda: None, lambda _: None); controller.refresh()
    group = tree.topLevelItem(0)
    timer = next(group.child(i) for i in range(group.childCount()) if group.child(i).text(0) == 'Timer')
    timer.setExpanded(True); tree.setCurrentItem(timer.child(0))
    identity = state.selected
    controller.refresh()
    assert tree.currentItem() is timer.child(0)
    state.numeric_results[index] = replace(numeric, inference=SimpleNamespace(text='000'))
    state.publish_cell_result(geom, SimpleNamespace(board=SimpleNamespace(extraction_valid=np.array([[True, False]]))))
    controller.refresh()
    assert state.selected == identity and tree.currentItem().text(1) == '000' and tree.currentItem().parent().isExpanded()
    group = tree.topLevelItem(0)
    grid = next(group.child(i) for i in range(group.childCount()) if group.child(i).text(0) == 'Grid')
    assert grid.child(1).text(1) == '1 cells recognized'
    tree.close(); app.processEvents()


def test_logical_group_fonts_survive_refresh_and_replacement(monkeypatch):
    import numpy as np
    from PySide6.QtWidgets import QTreeWidgetItemIterator

    app = QApplication.instance() or QApplication([])
    tree = QTreeWidget(); tree.setColumnCount(2)
    ds = game(0) + game(200) + [d('timer', (500, 0, 510, 10))]
    grid_index = next(i for i, item in enumerate(ds) if item.name == 'grid')
    timer_index = next(i for i, item in enumerate(ds) if item.name == 'timer')
    compact = SimpleNamespace(final_lattice=object(), candidate_geometry=None, accepted=False)
    grid = GeometryResult(grid_index, Crop((0, 0, 1, 1), False), compact)
    state = RecognitionSelection(); state.replace(RecognitionResult(ds, [grid]))
    state.numeric_results[timer_index] = NumericFailure(ds[timer_index], 'error', '')
    monkeypatch.setattr(state, '_eligible', lambda identity, value: True)
    state.publish_cell_result(state.snapshot.geometry_id(0),
                              SimpleNamespace(board=SimpleNamespace(extraction_valid=np.ones((1, 1), dtype=bool))))
    controller = ResultTreeController(tree, state, lambda: None, lambda _: None)

    def check_fonts():
        assert [tree.topLevelItem(i).text(0) for i in range(3)] == ['Game 1', 'Game 2', 'Unassociated detections']
        kinds = set()
        iterator = QTreeWidgetItemIterator(tree)
        while iterator.value() is not None:
            item = iterator.value()
            kind = item.data(0, Qt.ItemDataRole.UserRole).kind
            kinds.add(kind)
            assert item.font(0).bold() == (kind in ('game', 'unassociated'))
            assert not item.font(1).bold()
            iterator += 1
        return kinds

    controller.refresh()
    assert {'game', 'unassociated', 'detection', 'geometry', 'lattice', 'validation', 'cell', 'numeric'} <= check_fonts()
    group = tree.topLevelItem(0)
    timer = next(group.child(i) for i in range(group.childCount()) if group.child(i).text(0) == 'Timer')
    timer.setExpanded(True); tree.setCurrentItem(timer.child(0))
    identity = state.selected
    state.numeric_results[timer_index] = NumericFailure(ds[timer_index], 'replacement', '')
    controller.refresh()
    assert state.selected == identity and tree.currentItem().parent().isExpanded()
    check_fonts()
    state.replace(RecognitionResult(ds, [grid]), geometry_update=True)
    controller.refresh()
    check_fonts()
    tree.close(); app.processEvents()
