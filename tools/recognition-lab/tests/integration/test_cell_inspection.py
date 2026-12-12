"""Recognition-cell hit testing, selection and retained evidence."""
from types import SimpleNamespace

import numpy as np
import pytest

from cell_recognition.labels import CONTENT_CLASSES, SURFACE_CLASSES, VISIBLE_CLASSES
from recognition_lab.inspection.cell_inspection import cell_details, hit_cell, probability_rows, selected_bounds
from recognition_lab.viewer.cell_visualization import CellVisualizationCache, draw_cell_outline
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Crop, Detection, GeometryResult, RecognitionResult
from recognition_lab.app.main_window import MainWindow
from recognition_lab.viewer.viewport import ViewportTransform


def board(factorized=True):
    rows, columns = 2, 3
    x, y = np.array([2.25, 4.5, 8.25, 9.5]), np.array([1.5, 3.25, 8.75])
    rectangles = np.empty((rows, columns, 4), np.float64)
    rectangles[..., 0], rectangles[..., 2] = x[:-1], x[1:]
    rectangles[..., 1], rectangles[..., 3] = y[:-1, None], y[1:, None]
    images = np.arange(rows * columns * 32 * 32 * 3, dtype=np.uint32).astype(np.uint8).reshape(rows, columns, 32, 32, 3)
    visible = np.zeros((rows, columns, 16)); visible[..., 0] = .5; visible[..., 1:3] = .25
    return SimpleNamespace(rows=rows, columns=columns, x_edges=x, y_edges=y,
        source_rectangles=rectangles, cell_images=images,
        extraction_valid=np.array([[True, False, True], [True, True, True]]),
        visible_predictions=np.arange(rows * columns).reshape(rows, columns), visible_probabilities=visible,
        surface_probabilities=np.tile([.25, .75], (rows, columns, 1)) if factorized else None,
        content_probabilities=np.full((rows, columns, 15), 1/15) if factorized else None,
        invalid_mass=np.full((rows, columns), .125) if factorized else None)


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
    selection = RecognitionSelection()
    first = SimpleNamespace(board=board()); second = SimpleNamespace(board=board())
    selection.cell_result = first
    cache = CellVisualizationCache(); image = cache.get(first)
    assert selection.select_cell(0, 1) and selection.selected_cell == (0, 1)
    assert not selection.cell_result.board.extraction_valid[0, 1]
    assert selection.select_cell(1, 2) and cache.get(first) is image and len(calls) == 1
    selection.cell_result = second
    assert selection.selected_cell is None
    assert selection.select_cell(1, 0)
    selection.clear_cells()
    assert selection.selected_cell is None and selection.cell_result is None
    selection.cell_result = first; selection.select_cell(0, 0); selection.replace(None)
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
    b = board()
    detection = Detection('grid', .9, (0, 0, 10, 10))
    grid = GeometryResult(0, Crop((0, 0, 10, 10), False), None)
    result = RecognitionResult([detection], [grid])
    selection = RecognitionSelection(); selection.replace(result)
    selected_detection = selection.snapshot.roots[0].id
    selection.select(selected_detection)
    selection.cell_result = SimpleNamespace(board=b)
    events = []
    content = SimpleNamespace(value='Source image')
    content.currentText = lambda: content.value
    window = SimpleNamespace(content_mode=content, canvas=SimpleNamespace(transform=ViewportTransform(), image_size=(10, 10)),
        session=SimpleNamespace(selection=selection), inspector_tabs=SimpleNamespace(setCurrentWidget=lambda x: events.append('tab')),
        inspector_controller=SimpleNamespace(cell_inspector=object()), show_diagnostics=lambda: events.append('diagnostics'), redraw=lambda: events.append('redraw'),
        result_tree_controller=SimpleNamespace(sync_selection=lambda: events.append('tree')),
        refresh_selection=lambda: events.extend(['diagnostics', 'redraw']), layers=lambda: {'detections': True},
        vector_opacity=SimpleNamespace(value=lambda: 100))
    MainWindow.viewer_clicked(window, (4.5, 2))
    assert selection.selected_cell == (0, 1) and selection.selected == selected_detection and 'tree' not in events
    assert events[:3] == ['tab', 'diagnostics', 'redraw']
    content.value = 'Model input'
    MainWindow.viewer_clicked(window, (0, 0))
    assert selection.selected_cell == (0, 1)
    content.value = 'Recognized board'; window.canvas.image_size = (96, 64)
    window.canvas.transform = ViewportTransform(2, 3, 5)
    MainWindow.viewer_clicked(window, (131, 69))
    assert selection.selected_cell == (1, 2) and selection.selected == selected_detection
    content.value = 'Source image'; window.canvas.image_size = (10, 10)
    window.canvas.transform = ViewportTransform()
    MainWindow.viewer_clicked(window, (1, 1))
    assert selection.selected_cell is None and selection.selected == selected_detection and 'tree' in events
    selection.clear_cells()
    MainWindow.viewer_clicked(window, (1, 1))
    assert selection.selected == selected_detection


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
