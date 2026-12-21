"""Recognition-cell hit testing, selection and retained evidence."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from recognition_lab.inspection.cell_inspection import cell_details, hit_cell, probability_rows, selected_bounds
from recognition_lab.recognition.state import ResultId
from recognition_lab.viewer.cell_visualization import CellVisualizationCache, draw_cell_outline
from tests.support.cells import board, geometry, publish, recognized_selection
from recognition_lab.app.main_window import MainWindow
from recognition_lab.viewer.viewport import ViewportTransform


@pytest.mark.parametrize('mode,point,expected', [
    ('Source image', (2.25, 1.5), (0, 0)),
    ('Source image', (4.5, 3.25), (1, 1)),
    ('Source image', (8.249, 3.249), (0, 1)),
    ('Source image', (9.5, 3), None), ('Source image', (3, 8.75), None),
    ('Source image', (2.249, 3), None), ('Source image', (3, 1.499), None),
    ('Recognized board', (0, 0), (0, 0)), ('Recognized board', (32, 32), (1, 1)),
    ('Recognized board', (95.99, 63.99), (1, 2)),
    ('Recognized board', (96, 0), None), ('Recognized board', (0, 64), None),
    ('Recognized board', (-.01, 0), None), ('Model input', (3, 2), None),
    ('Model output', (3, 2), None), ('Source image', (float('nan'), 2), None),
])
def test_hit_testing(mode, point, expected):
    assert hit_cell(board(), mode, *point) == expected


def test_selected_geometry_and_inspector_details():
    b = board()
    assert selected_bounds(b, (1, 1), 'Source image') == (4.5, 3.25, 8.25, 8.75)
    assert selected_bounds(b, (1, 1), 'Recognized board') == (32, 32, 64, 64)
    assert selected_bounds(b, (1, 1), 'Model input') is None
    assert selected_bounds(b, (2, 1), 'Source image') is None
    detail = cell_details(b, (1, 1))
    assert detail.row == 1 and detail.column == 1 and detail.rectangle == (4.5, 3.25, 8.25, 8.75)
    assert np.shares_memory(detail.patch, b.cell_images)
    np.testing.assert_array_equal(detail.patch, b.cell_images[1, 1])
    assert detail.prediction == VISIBLE_CLASSES[4] and detail.confidence == .5
    assert len(detail.visible) == 16 and [name for name, _ in detail.visible] == list(VISIBLE_CLASSES)
    assert len(detail.surface) == 2 and {name for name, _ in detail.surface} == set(SURFACE_CLASSES)
    assert len(detail.content) == 15 and [name for name, _ in detail.content] == list(CONTENT_CLASSES)
    assert detail.invalid_mass == .125
    invalid = cell_details(b, (0, 1))
    assert not invalid.valid and invalid.prediction is invalid.confidence is invalid.visible is None
    assert invalid.surface is invalid.content is invalid.invalid_mass is None
    np.testing.assert_array_equal(invalid.patch, b.cell_images[0, 1])
    independent = cell_details(board(False), (0, 0))
    assert independent.surface is independent.content is independent.invalid_mass is None
    assert probability_rows(('a', 'b', 'c'), [.1, .7, .7]) == (('b', .7), ('c', .7), ('a', .1))


def test_result_identity_and_cache_survive_selection_only(monkeypatch):
    from recognition_lab.viewer import cell_visualization
    calls = []
    monkeypatch.setattr(cell_visualization, 'render_board', lambda b: calls.append(b) or object())
    selection = recognized_selection(board())
    first = selection.cell_result
    second = replace(first, board=board())
    cache = CellVisualizationCache(); image = cache.get(first)
    assert selection.select_cell(0, 1) and selection.selected_cell == (0, 1)
    assert not selection.cell_result.board.extraction_valid[0, 1]
    assert selection.select_cell(1, 2) and cache.get(first) is image and len(calls) == 1
    publish(selection, second)
    assert selection.selected_cell is None
    assert selection.select_cell(1, 0)
    selection.clear_cells()
    assert selection.selected_cell is None and selection.cell_result is None
    publish(selection, first); selection.select_cell(0, 0); selection.replace(None)
    assert selection.selected_cell is None


def test_highlight_uses_exact_bounds_and_screen_consistent_strokes():
    class Canvas:
        def __init__(self): self.draws = []
        def drawRect(self, rect, paint):
            self.draws.append(((rect.left(), rect.top(), rect.right(), rect.bottom()),
                               paint.getStrokeWidth(), paint.getColor()))
    canvas = Canvas()
    bounds = selected_bounds(board(), (1, 1), 'Source image')
    draw_cell_outline(canvas, bounds, 4, 2)
    assert len(canvas.draws) == 2
    assert canvas.draws[0][0] == pytest.approx(bounds)
    assert [entry[1] for entry in canvas.draws] == pytest.approx([2, 1])
    assert [entry[2] for entry in canvas.draws] == [0xff000000, 0xffffffff]
    draw_cell_outline(canvas, selected_bounds(board(), (1, 1), 'Model output'), 4, 2)
    assert len(canvas.draws) == 2


def test_click_priority_modes_and_detection_fallback():
    selection = recognized_selection(board())
    cell_identity = ResultId(selection.snapshot.detection_id(0).snapshot, 'cell', 0)
    selected_detection = selection.selected
    events = []
    content = SimpleNamespace(value='Source image')
    content.currentText = lambda: content.value
    window = SimpleNamespace(active_content_selector=lambda: content, canvas=SimpleNamespace(transform=ViewportTransform(), image_size=(10, 10), annotation_at=lambda *_: None),
        explorer_tabs=SimpleNamespace(currentWidget=object), performance_panel=SimpleNamespace(explorer=object()),
        actions={'select_cells': SimpleNamespace(isEnabled=lambda: False, isChecked=lambda: False)},
        session=SimpleNamespace(selection=selection), inspect_recognition_selection=lambda *, page=None: (
            (events.append('tab') if page else None), events.extend(['diagnostics', 'redraw'])),
        inspector_controller=SimpleNamespace(cell_inspector=object()), show_diagnostics=lambda: events.append('diagnostics'), redraw=lambda: events.append('redraw'),
        result_tree_controller=SimpleNamespace(sync_selection=lambda: events.append('tree')),
        refresh_selection=lambda **kwargs: events.extend(['diagnostics', 'redraw']), layers=lambda: {'detections': True},
        vector_opacity=SimpleNamespace(value=lambda: 100))
    MainWindow.viewer_clicked(window, (4.5, 2))
    assert selection.selected_cell == (0, 1) and selection.selected == cell_identity and 'tree' in events
    assert events[:2] == ['tree', 'tab']
    assert events[2:] == ['diagnostics', 'redraw']
    content.value = 'Model input'
    MainWindow.viewer_clicked(window, (0, 0))
    assert selection.selected_cell == (0, 1)
    from recognition_lab.viewer.content import ViewerContent

    window.viewer_content = ViewerContent(window.session, window.canvas, content, None, None, None, None)
    window.viewer_content.board_identity = selection.geometry_id()
    window.viewer_content.board_result = selection.cell_result
    content.value = 'Recognized board'; window.canvas.image_size = (96, 64)
    window.canvas.transform = ViewportTransform(2, 3, 5)
    MainWindow.viewer_clicked(window, (131, 69))
    assert selection.selected_cell == (1, 2) and selection.selected == cell_identity
    content.value = 'Source image'; window.canvas.image_size = (10, 10)
    window.canvas.transform = ViewportTransform()
    MainWindow.viewer_clicked(window, (2.1, 1.1))
    assert selection.selected_cell is None and selection.selected == selected_detection and 'tree' in events
    selection.clear_cells()
    MainWindow.viewer_clicked(window, (2.1, 1.1))
    assert selection.selected == selected_detection


def _inspection_window(selection, events):
    content = SimpleNamespace(currentText=lambda: 'Source image')
    return SimpleNamespace(
        active_content_selector=lambda: content,
        explorer_tabs=SimpleNamespace(currentWidget=object), performance_panel=SimpleNamespace(explorer=object()),
        canvas=SimpleNamespace(transform=ViewportTransform(), image_size=(40, 20), annotation_at=lambda *_: None),
        actions={'select_cells': SimpleNamespace(isEnabled=lambda: False, isChecked=lambda: False)},
        session=SimpleNamespace(selection=selection),
        inspect_recognition_selection=lambda *, page=None: events.append(
            'inspector' if page else ('follow', selection.selected)),
        inspector_controller=SimpleNamespace(cell_inspector=object()),
        result_tree_controller=SimpleNamespace(sync_selection=lambda: events.append(('tree', selection.selected))),
        layers=lambda: {'detections': False}, vector_opacity=SimpleNamespace(value=lambda: 0),
        show_diagnostics=lambda: events.append('diagnostics'), redraw=lambda: events.append('redraw'),
    )


@pytest.mark.parametrize('target,point', [
    ('timer', (4, 14)),
    ('reset', (21, 1)),
    ('other_game', (14, 2)),
])
def test_cell_inspection_transitions_to_detection_in_one_click(target, point):
    """Timer, Reset and another game's boxes remain selectable when hidden."""
    from recognition_lab.recognition.results import Detection

    selection = recognized_selection(board())
    result = selection.snapshot.result
    # Add a second game's grid and one Reset Button after the existing Timer.
    other_game_index = len(result.detections)
    result.detections.append(Detection('grid', .9, (12, 0, 20, 8)))
    result.grids.append(geometry(len(result.grids), board(offset=12)))
    result.detections.append(Detection('reset_button', .9, (20, 0, 24, 4)))
    detection_index = {'timer': 1, 'other_game': other_game_index, 'reset': len(result.detections) - 1}[target]
    events = []
    window = _inspection_window(selection, events)
    selection.select_cell(0, 0)
    MainWindow.viewer_clicked(window, point)
    assert selection.selected == selection.snapshot.detection_id(detection_index)
    assert selection.selected_cell is None
    assert events == [('tree', selection.selected), ('follow', selection.selected)]


def test_valid_cell_and_empty_background_keep_existing_selection_behavior():
    selection = recognized_selection(board())
    events = []
    window = _inspection_window(selection, events)
    cell_identity = ResultId(selection.snapshot.detection_id(0).snapshot, 'cell', 0)
    MainWindow.viewer_clicked(window, (3, 2))
    assert selection.selected_cell == (0, 0) and selection.selected == cell_identity
    assert events[:2] == [('tree', selection.selected), 'inspector']
    events.clear()
    MainWindow.viewer_clicked(window, (39, 19))
    assert selection.selected is None and selection.selected_cell is None
    assert events == [('tree', None), ('follow', None)]


def test_inspector_empty_valid_and_invalid_states_without_rebuilding(monkeypatch):
    from recognition_lab.inspection import cell_inspector as module
    class Label:
        def setText(self, value): self.text = value
        def setWordWrap(self, value): pass
        def setVisible(self, value): self.visible = value
        def clear(self): pass
        def setPixmap(self, pixmap): self.pixmap = pixmap
    class Layout:
        def __init__(self): self.widgets = []
        def count(self): return len(self.widgets)
        def takeAt(self, index):
            widget = self.widgets.pop(index)
            return SimpleNamespace(widget=lambda: SimpleNamespace(deleteLater=lambda: None))
        def addWidget(self, widget): self.widgets.append(widget)
    images = []
    class Image:
        Format = SimpleNamespace(Format_RGB888=object())
        def __init__(self, *args): images.append(args)
        def copy(self): return self
    scales = []
    class Pixmap:
        @staticmethod
        def fromImage(image): return Pixmap()
        def scaled(self, *args): scales.append(args); return self
    monkeypatch.setattr(module, 'QImage', Image)
    monkeypatch.setattr(module, 'QPixmap', Pixmap)
    monkeypatch.setattr(module, 'QLabel', lambda text='': SimpleNamespace(setWordWrap=lambda value: None, text=text))
    sections = []
    panel = SimpleNamespace(_initialized=False, _result=None, _selected=None, prediction_layout=Layout(),
                            summary=Label(), preview_title=Label(), preview=Label(),
                            _add_probabilities=lambda title, rows: sections.append((title, rows)))
    module.CellInspector.set_selection(panel, None, None)
    assert 'No cell recognition result' in panel.summary.text
    result = SimpleNamespace(board=board())
    module.CellInspector.set_selection(panel, result, None)
    assert 'select a cell' in panel.summary.text
    module.CellInspector.set_selection(panel, result, (1, 1))
    assert panel.preview_title.text == 'Extracted model input (32 × 32 RGB)'
    assert images[-1][1:4] == (32, 32, 96)
    assert len(sections) == 3 and len(sections[0][1]) == 16 and len(sections[2][1]) == 15
    module.CellInspector.set_selection(panel, result, (1, 1))
    assert len(sections) == 3
    module.CellInspector.set_selection(panel, result, (0, 1))
    assert 'not meaningful' in panel.summary.text and len(sections) == 3
    variable = board()
    variable.cell_images = variable.cell_images[:, :, :13, :11, :]
    module.CellInspector.set_selection(panel, SimpleNamespace(board=variable), (1, 1))
    assert panel.preview_title.text == 'Extracted model input (11 × 13 RGB)'
    assert images[-1][1:4] == (11, 13, 33)
    assert images[-1][4] is Image.Format.Format_RGB888
    np.testing.assert_array_equal(np.asarray(images[-1][0]), variable.cell_images[1, 1])
    assert scales[-1] == (128, 128, module.Qt.AspectRatioMode.KeepAspectRatio,
                          module.Qt.TransformationMode.FastTransformation)


@pytest.mark.parametrize('annotation_over_cell', [True, False])
def test_select_cells_ignores_non_cell_annotations(annotation_over_cell):
    from recognition_lab.viewer.selection import AnnotationHit

    selection = recognized_selection(board())
    events = []
    identity = selection.snapshot.detection_id(1)
    # This is a non-cell result annotation. Place it over a valid cell or outside
    # every valid cell while remaining in the source image.
    bounds = (4.5, 3.25, 8.25, 8.75) if annotation_over_cell else (12, 12, 14, 14)
    canvas = SimpleNamespace(transform=ViewportTransform(), image_size=(40, 20),
                             annotation_at=lambda *_: AnnotationHit(bounds, identity))
    action = SimpleNamespace(isEnabled=lambda: True, isChecked=lambda: True)
    window = SimpleNamespace(
        active_content_selector=lambda: SimpleNamespace(currentText=lambda: 'Source image'), canvas=canvas,
        explorer_tabs=SimpleNamespace(currentWidget=object), performance_panel=SimpleNamespace(explorer=object()),
        actions={'select_cells': action}, session=SimpleNamespace(selection=selection),
        inspect_recognition_selection=lambda *, page=None: (
            (events.append('inspector') if page else None), events.append('refresh')),
        inspector_controller=SimpleNamespace(cell_inspector=object()),
        result_tree_controller=SimpleNamespace(sync_selection=lambda: events.append('tree')),
        refresh_selection=lambda **kwargs: events.append('refresh'),
        show_diagnostics=lambda: events.append('diagnostics'), redraw=lambda: events.append('redraw'),
    )
    if annotation_over_cell:
        MainWindow.viewer_clicked(window, (5, 4), extend=True)
        assert selection.selected_cell == (1, 1)
        assert selection.refresh_cells == ((1, 1),)
        assert selection.selected.kind == 'cell'
        assert events == ['tree', 'inspector', 'refresh']
    else:
        previous = selection.selected_cell
        MainWindow.viewer_clicked(window, (13, 13), extend=True)
        assert selection.selected_cell == previous
        assert selection.selected != identity
        assert events == []
