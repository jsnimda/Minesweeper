"""Board presentation and source-aligned cell overlays."""
from types import SimpleNamespace

import numpy as np
import skia

from cell_recognition.labels import VISIBLE_CLASSES
from recognition_lab.viewer.cell_visualization import (STATE_LABELS, confidence_color,
                                                draw_cells, visible_rectangles)


def board():
    predictions = np.arange(15, dtype=np.int64).reshape(3, 5)
    valid = np.ones((3, 5), dtype=bool)
    return SimpleNamespace(rows=3, columns=5, visible_predictions=predictions, extraction_valid=valid,
                           confidence=np.full((3, 5), .5), x_edges=np.array([.25, 2.5, 5.75, 9., 14., 20.]),
                           y_edges=np.array([.5, 3.25, 9.5, 14.]))


def test_canonical_labels_and_fixed_confidence_scale():
    assert set(STATE_LABELS) == set(VISIBLE_CLASSES)
    assert len(set(STATE_LABELS.values())) == 16
    assert [confidence_color(x) for x in (0, .25, .5, .75, 1)] == [
        0xffff0000, 0xffff8000, 0xffffff00, 0xff80ff00, 0xff00ff00]


def test_fractional_nonuniform_rectangles_and_clipping():
    b = board()
    assert list(visible_rectangles(b, (2.6, 1., 10., 4.))) == [
        (0, 1, (2.5, .5, 5.75, 3.25)), (0, 2, (5.75, .5, 9., 3.25)),
        (0, 3, (9., .5, 14., 3.25)), (1, 1, (2.5, 3.25, 5.75, 9.5)),
        (1, 2, (5.75, 3.25, 9., 9.5)), (1, 3, (9., 3.25, 14., 9.5))]
    assert list(visible_rectangles(b, (30., 30., 40., 40.))) == []



def test_overlay_color_invalid_and_opacity():
    b = board()
    b.extraction_valid[0, 0] = False
    before = (b.visible_predictions.copy(), b.extraction_valid.copy(), b.confidence.copy(),
              b.x_edges.copy(), b.y_edges.copy())
    surface = skia.Surface(24, 18)
    canvas = surface.getCanvas(); canvas.clear(0xffffffff)
    draw_cells(canvas, b, 'Confidence', 1, 1, (0, 0, 24, 18))
    pixels = surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType,
                                                  alphaType=skia.AlphaType.kUnpremul_AlphaType)
    assert tuple(pixels[1, 1, :3]) != (255, 255, 0)
    assert tuple(pixels[2, 4, :3]) == (255, 255, 0)
    empty = skia.Surface(24, 18); empty.getCanvas().clear(0xffffffff)
    draw_cells(empty.getCanvas(), b, 'Predicted states', 0, 1, (0, 0, 24, 18))
    actual = empty.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType,
                                                alphaType=skia.AlphaType.kUnpremul_AlphaType)
    assert np.all(actual[:, :, :3] == 255)
    for array, expected in zip((b.visible_predictions, b.extraction_valid, b.confidence, b.x_edges, b.y_edges), before):
        np.testing.assert_array_equal(array, expected)




def test_refresh_selection_uses_coalesced_source_bounds():
    from recognition_lab.viewer.cell_visualization import draw_refresh_cells

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint):
            self.rects.append((rect.left(), rect.top(), rect.right(), rect.bottom()))

    b = board()
    cells = ((0, 1), (0, 2), (1, 4))
    canvas = Canvas()
    draw_refresh_cells(canvas, b, cells, 2, 1)
    assert canvas.rects == [(2.5, .5, 9., 3.25)] * 2 + [(14., 3.25, 20., 9.5)] * 2
