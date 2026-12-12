"""Board presentation and source-aligned cell overlays."""
from types import SimpleNamespace

import numpy as np
from PIL import Image
import skia

from cell_recognition.labels import VISIBLE_CLASSES
from recognition_lab.viewer.cell_visualization import (STATE_LABELS, CellVisualizationCache, confidence_color,
                                                draw_cells, overlay_available, render_board, visible_rectangles)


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


def test_board_size_row_major_invalid_and_no_mutation():
    b = board()
    old_predictions, old_valid = b.visible_predictions.copy(), b.extraction_valid.copy()
    image = render_board(b)
    assert image.size == (160, 96)
    # Distinct standard backgrounds for empty, hidden and exploded mine.
    assert image.getpixel((3, 3)) != image.getpixel((4 * 32 + 3, 1 * 32 + 3))
    assert image.getpixel((2 * 32 + 2, 2 * 32 + 2)) != image.getpixel((3, 3))
    b.extraction_valid[0, 0] = False
    invalid = render_board(b)
    assert invalid.getpixel((2, 2)) != image.getpixel((2, 2))
    assert invalid.getpixel((2, 2)) == (112, 42, 131)
    np.testing.assert_array_equal(b.visible_predictions, old_predictions)
    old_valid[0, 0] = False
    np.testing.assert_array_equal(b.extraction_valid, old_valid)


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


def test_cache_and_availability(monkeypatch):
    from recognition_lab.viewer import cell_visualization as module
    b = board(); first, second = SimpleNamespace(board=b), SimpleNamespace(board=b)
    calls = []
    monkeypatch.setattr(module, 'render_board', lambda value: calls.append(value) or Image.new('RGB', (1, 1)))
    cache = CellVisualizationCache()
    assert cache.get(first, build=False) is None and not calls
    initial = cache.get(first)
    assert cache.get(first) is initial and calls == [b]
    assert cache.get(second) is not initial and calls == [b, b]
    assert cache.get(None) is None and cache.result is cache.image is None
    assert overlay_available('Source image', first)
    for mode in ('Model input', 'Model output', 'Recognized board'):
        assert not overlay_available(mode, first)
    assert not overlay_available('Source image', None)


def test_flag_on_mine_is_rendered_distinctly():
    b = SimpleNamespace(rows=1, columns=3,
                        visible_predictions=np.array([[10, 11, 15]]),
                        extraction_valid=np.ones((1, 3), dtype=bool))
    pixels = np.asarray(render_board(b))
    ordinary_flag, mine, composite = np.split(pixels, 3, axis=1)
    assert not np.array_equal(composite, ordinary_flag)
    assert not np.array_equal(composite, mine)
    assert (composite[..., 0] > composite[..., 1]).any()


def test_refresh_selection_uses_coalesced_source_and_board_bounds():
    from recognition_lab.viewer.cell_visualization import draw_refresh_cells

    class Canvas:
        def __init__(self): self.rects = []
        def drawRect(self, rect, paint):
            self.rects.append((rect.left(), rect.top(), rect.right(), rect.bottom()))

    b = board()
    cells = ((0, 1), (0, 2), (1, 4))
    canvas = Canvas()
    draw_refresh_cells(canvas, b, cells, 'Source image', 2, 1)
    assert canvas.rects == [(2.5, .5, 9., 3.25)] * 2 + [(14., 3.25, 20., 9.5)] * 2
    canvas = Canvas()
    draw_refresh_cells(canvas, b, cells, 'Recognized board', 2, 1)
    assert canvas.rects == [(32., 0., 96., 32.)] * 2 + [(128., 32., 160., 64.)] * 2
