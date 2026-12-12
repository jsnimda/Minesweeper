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
