import pytest
import skia

from recognition_lab.viewer.rendering import RecognitionStyle, draw
from recognition_lab.recognition.results import Detection, RecognitionResult


@pytest.mark.parametrize('dpr,magnification', [(1., 2.), (2., 2.), (3., 6.)])
def test_detection_labels_use_logical_pixel_size_and_avoid_overlap(dpr, magnification):
    class Canvas:
        def __init__(self): self.rects = []; self.fonts = []
        def drawRect(self, rect, paint):
            if paint.getStyle() == skia.Paint.kFill_Style:
                self.rects.append(rect)
        def drawString(self, text, x, y, font, paint): self.fonts.append(font.getSize())
    canvas = Canvas()
    detections = [Detection('grid', .9, (10., 20., 50., 60.)) for _ in range(2)]
    draw(canvas, RecognitionResult(detections), {'detections': True},
         RecognitionStyle(), magnification, dpr)
    assert canvas.fonts == pytest.approx([13*dpr/magnification]*2)
    assert len(canvas.rects) == 2 and canvas.rects[1].top() > canvas.rects[0].bottom()


class RasterAnnotations:
    def __init__(self, width, height, scale=1, dpr=1, offset=(0, 0)):
        self.surface = skia.Surface(width * dpr, height * dpr)
        self.canvas = self.surface.getCanvas()
        self.canvas.clear(skia.ColorTRANSPARENT)
        self.canvas.scale(dpr, dpr)
        self.canvas.translate(*offset)
        self.canvas.scale(scale, scale)
        self.viewport = (-offset[0] / scale, -offset[1] / scale,
                         (width - offset[0]) / scale, (height - offset[1]) / scale)
        self.scale = scale
        self.dpr = dpr
        self.offset = offset
        self.labels = {}
        self.events = []

    def drawRect(self, rect, paint):
        if paint.getStyle() == skia.Paint.kFill_Style:
            self.background = tuple(rect)
            self.background_color = paint.getColor()
        self.canvas.drawRect(rect, paint)

    def drawString(self, text, *args):
        self.labels[text] = self.background, self.background_color
        self.events.append(text)
        self.canvas.drawString(text, *args)

    def drawLine(self, *args):
        self.events.append('line')
        self.canvas.drawLine(*args)

    def drawPoints(self, *args):
        self.canvas.drawPoints(*args)

    def render(self, result, layers, numeric=(), **kwargs):
        draw(self, result, layers, RecognitionStyle(), self.scale * self.dpr, self.dpr,
             numeric, (600, 600), viewport=self.viewport, **kwargs)
        return self

    def assert_labels_are_visible_and_disjoint(self):
        pixels = self.surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
        rects = []
        for rect, color in self.labels.values():
            left, top, right, bottom = rect
            vx, vy, vr, vb = self.viewport
            assert vx <= left < right <= vr and vy <= top < bottom <= vb
            assert all(not (left < r and l < right and top < b and t < bottom) for l, t, r, b in rects)
            rects.append(rect)
            # Top-left padding is solid background, including where grid strokes run behind it.
            x = int((left * self.scale + self.offset[0] + 1) * self.dpr)
            y = int((top * self.scale + self.offset[1] + 1) * self.dpr)
            assert tuple(pixels[y, x]) == ((color >> 16) & 255, (color >> 8) & 255, color & 255, 255)


def test_mixed_annotation_raster_preserves_preferred_positions_and_paint_order():
    from types import SimpleNamespace

    import numpy as np

    from recognition_lab.recognition.results import GeometryResult
    from recognition_lab.viewer.visualization_scope import VisualizationScope

    candidate = SimpleNamespace(x_edges=np.linspace(20, 120, 101), y_edges=np.linspace(82, 182, 101))
    compact = SimpleNamespace(candidate_geometry=candidate, accepted=True, status='accepted')
    result = RecognitionResult([Detection('timer', .9, (20, 35, 50, 56)),
                                Detection('grid', .9, (20, 78, 100, 115))],
                               [GeometryResult(1, None, compact)])
    layers = {'detections': True, 'numeric': True, 'boundaries': True, 'centers': True}
    numeric = ((0, '001'),)
    params = dict(width=290, height=200, scale=1, dpr=2, offset=(-3, 2))
    scope = VisualizationScope()

    def render(**kwargs):
        return RasterAnnotations(**params).render(result, layers, numeric, scope=scope, **kwargs)

    detection = 'grid 0.90'
    diagnostic = '100×100 accepted board board: accepted'
    ordinary = render()
    ordinary.assert_labels_are_visible_and_disjoint()
    assert ordinary.labels['timer 0.90'][0][:2] == (20, 16)
    assert ordinary.labels['001'][0][:2] == (20, 59)
    assert ordinary.labels[detection][0][:2] != (20, 59)
    assert ordinary.labels[diagnostic][0][:2] != (20, 61)
    assert ordinary.events[-4:] == ['timer 0.90', detection, '001', diagnostic]
    assert 'line' in ordinary.events[:-4]
    assert ordinary.labels == render().labels

    selected = render(selected_diagnostic=(0, None))
    selected.assert_labels_are_visible_and_disjoint()
    assert selected.labels[diagnostic][0][:2] == (20, 61)
    assert selected.labels['001'][0][:2] != (20, 59)


def test_raster_suppression_and_restoration_after_zoom():
    result = RecognitionResult([Detection('timer', .9, (5, 0, 500, 4)),
                                Detection('game_content', .9, (120, 0, 500, 4))])
    layers = {'detections': True, 'numeric': True}
    numeric = ((0, '123456789012'),)

    def render(scale, **kwargs):
        return RasterAnnotations(246, 22, scale=scale).render(result, layers, numeric, **kwargs)

    far = render(.25)
    far.assert_labels_are_visible_and_disjoint()
    assert '123456789012' in far.labels and 'game_content 0.90' not in far.labels
    near = render(1)
    near.assert_labels_are_visible_and_disjoint()
    assert 'game_content 0.90' in near.labels
    assert render(.25).labels == far.labels
    selected = render(.25, selected_detection=1)
    selected.assert_labels_are_visible_and_disjoint()
    assert 'game_content 0.90' in selected.labels and '123456789012' not in selected.labels


def test_raster_placement_reacts_to_panning_and_viewport_width():
    result = RecognitionResult([Detection('grid', .9, (90, 30, 110, 45))])
    layers = {'detections': True}
    label = 'grid 0.90'

    def render(width, offset):
        raster = RasterAnnotations(width, 70, offset=offset).render(result, layers)
        raster.assert_labels_are_visible_and_disjoint()
        return raster.labels[label][0]

    preferred = render(200, (0, 0))
    assert preferred[:2] == (90, 11)
    assert render(120, (0, 0)) != preferred
    assert render(120, (-50, 0)) == preferred
    assert render(200, (0, 0)) == preferred
