from types import SimpleNamespace

import numpy as np
import pytest
import skia

from recognition_lab.viewer.rendering import COLORS, RecognitionStyle, draw
from recognition_lab.recognition.results import Crop, GeometryResult, RecognitionResult


def geometry(accepted, offset=0):
    candidate = SimpleNamespace(x_edges=np.array([10., 20., 30.]) + offset,
                                y_edges=np.array([10., 20., 30.]))
    compact = SimpleNamespace(accepted=accepted, status='accepted' if accepted else 'rejected',
                              candidate_geometry=candidate, boundary_search=None)
    return GeometryResult(0, Crop((0, 0, 90, 50), False), compact)


@pytest.mark.parametrize('accepted_values', [[False], [True], [False, True], [True, False]])
def test_candidate_dash_is_isolated_on_real_skia_canvas(accepted_values):
    surface = skia.Surface(180, 100)

    class Canvas:
        def __init__(self, target): self.target = target; self.effects = []; self.rect_effects = []
        def drawRect(self, rect, paint):
            if paint.getStyle() == skia.Paint.kStroke_Style:
                self.rect_effects.append(paint.getPathEffect() is not None)
            self.target.drawRect(rect, paint)
        def drawLine(self, *args):
            self.effects.append(args[-1].getPathEffect() is not None)
            self.target.drawLine(*args)
        def __getattr__(self, name): return getattr(self.target, name)

    canvas = Canvas(surface.getCanvas())
    grids = [geometry(accepted, i*50) for i, accepted in enumerate(accepted_values)]
    draw(canvas, RecognitionResult(grids=grids), {'boundaries': True, 'crops': True},
         style=RecognitionStyle(), magnification=1., dpr=1.)
    assert canvas.effects == [False for accepted in accepted_values for effect in range(6)]
    assert canvas.rect_effects == [False] * len(accepted_values) + [not accepted for accepted in accepted_values]


@pytest.mark.parametrize(('boundaries', 'centers'), [
    (False, False), (True, False), (False, True), (True, True),
])
@pytest.mark.parametrize(('mode', 'magnification', 'dpr'), [
    ('screen', 1., 1.), ('image', 2., 1.5), ('screen', .5, 2.), ('image', .25, 2.),
])
def test_cell_centers_use_fractional_midpoints(boundaries, centers, mode, magnification, dpr):
    from recognition_lab.viewer.visualization_scope import VisualizationScope

    grid = geometry(True)
    candidate = grid.compact_result.candidate_geometry
    candidate.x_edges = [10.25, 17.5, 31.75]
    candidate.y_edges = [8.125, 26.5]
    lines = []
    paints = []

    class Canvas:
        def drawLine(self, x1, y1, x2, y2, paint):
            lines.append((x1, y1, x2, y2))
            paints.append((paint.getStrokeWidth(), paint.isAntiAlias(), paint.getColor()))

        def __getattr__(self, name):
            return getattr(surface.getCanvas(), name)

    surface = skia.Surface(180, 100)
    style = RecognitionStyle(mode, 3, .5)
    draw(Canvas(), RecognitionResult(grids=[grid, geometry(True, offset=50)]),
         {'boundaries': boundaries, 'centers': centers},
         style, magnification, dpr, scope=VisualizationScope(grids=frozenset({0})))
    expected = []
    if boundaries:
        expected.extend([
            (10.25, 8.125, 10.25, 26.5), (17.5, 8.125, 17.5, 26.5),
            (31.75, 8.125, 31.75, 26.5), (10.25, 8.125, 31.75, 8.125),
            (10.25, 26.5, 31.75, 26.5),
        ])
    boundary_count = len(expected)
    if centers and magnification >= .5:
        radius = 3.5 / magnification
        y = 17.3125
        xs = (13.875, 24.625) if magnification >= 1 else (24.625,)
        for x in xs:
            expected.extend([(x - radius, y, x + radius, y),
                             (x, y - radius, x, y + radius)])
    assert lines == expected
    assert paints[boundary_count:] == [
        (1 / magnification, True, style.color(COLORS['accepted']))
    ] * (len(expected) - boundary_count)
