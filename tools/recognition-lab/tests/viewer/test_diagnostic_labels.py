import numpy as np
import pytest
import skia

from recognition_lab.viewer.rendering import RecognitionStyle, draw
from recognition_lab.recognition.results import Detection, RecognitionResult
from recognition_lab.recognition.state import ResultId, ResultSnapshot
from recognition_lab.viewer.selection import hit_annotation
from recognition_lab.viewer.viewport import ViewportTransform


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
    assert len(canvas.rects) == 2 and canvas.rects[1].top() >= canvas.rects[0].bottom()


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


    def saveLayerAlpha(self, *args):
        return self.canvas.saveLayerAlpha(*args)

    def restoreToCount(self, count):
        self.canvas.restoreToCount(count)

    def render(self, result, layers, numeric=(), *, style=RecognitionStyle(), **kwargs):
        draw(self, result, layers, style, self.scale * self.dpr, self.dpr,
             numeric, (600, 600), **kwargs)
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

    from recognition_lab.recognition.results import GeometryResult
    from recognition_lab.viewer.visualization_scope import VisualizationScope

    candidate = SimpleNamespace(x_edges=np.linspace(20, 120, 101), y_edges=np.linspace(82, 182, 101))
    compact = SimpleNamespace(candidate_geometry=candidate, accepted=True, status='accepted')
    result = RecognitionResult([Detection('timer', .9, (20, 35, 50, 56)),
                                Detection('grid', .9, (20, 78, 100, 115))],
                               [GeometryResult(1, None, compact)])
    layers = {'detections': True, 'numeric': True, 'boundaries': True}
    numeric = ((0, '001'),)
    params = dict(width=290, height=200, scale=1, dpr=2, offset=(-3, 2))
    scope = VisualizationScope()

    def render():
        return RasterAnnotations(**params).render(result, layers, numeric, scope=scope)

    detection = 'grid 0.90'
    diagnostic = '100×100 accepted board board: accepted'
    ordinary = render()
    ordinary.assert_labels_are_visible_and_disjoint()
    assert ordinary.labels['timer 0.90'][0][:2] == (20, 16)
    assert ordinary.labels['001'][0][:2] == (20, 56)
    assert ordinary.labels[detection][0][0] == ordinary.labels[diagnostic][0][0] == 20
    assert ordinary.labels[detection][0][1] >= ordinary.labels['001'][0][3]
    assert ordinary.labels[diagnostic][0][1] >= ordinary.labels[detection][0][3]
    assert ordinary.events[-4:] == ['timer 0.90', detection, '001', diagnostic]
    assert 'line' in ordinary.events[:-4]
    assert ordinary.labels == render().labels
    translucent = RasterAnnotations(**params).render(
        result, layers, numeric, scope=scope, style=RecognitionStyle(opacity=0), annotation_opacity=.5,
    )
    assert translucent.labels == ordinary.labels
    pixels = translucent.surface.makeImageSnapshot().toarray()
    for name in ('timer 0.90', detection, '001', diagnostic):
        (left, top, _, _), _ = translucent.labels[name]
        x = int((left + params['offset'][0] + 5) * params['dpr'])
        y = int((top + params['offset'][1] + 1) * params['dpr'])
        assert pixels[y, x, 3] == 128


def test_raster_zoom_restores_preferred_vertical_spacing():
    detections = [Detection('grid', .9, (20, 40, 100, 60)),
                  Detection('grid', .8, (20, 55, 100, 75))]
    result = RecognitionResult(detections)
    layers = {'detections': True}

    def render(scale, result=result):
        raster = RasterAnnotations(300, 200, scale=scale).render(result, layers)
        raster.assert_labels_are_visible_and_disjoint()
        return raster.labels

    far = render(1)
    assert far['grid 0.90'][0][:2] == (20, 21)
    assert far['grid 0.80'][0][0] == 20
    assert far['grid 0.80'][0][1] >= far['grid 0.90'][0][3]
    assert render(1, RecognitionResult(detections[1:]))['grid 0.80'][0][:2] == (20, 36)
    near = render(2)
    assert near['grid 0.90'][0][:2] == (20, 30.5)
    assert near['grid 0.80'] == render(2, RecognitionResult(detections[1:]))['grid 0.80']
    assert render(1) == far


def test_raster_pan_and_resize_keep_source_positions_and_clip_at_surface_edge():
    result = RecognitionResult([Detection('grid', .9, (90, 30, 110, 45))])
    layers = {'detections': True}
    label = 'grid 0.90'

    full = RasterAnnotations(200, 70).render(result, layers)
    full.assert_labels_are_visible_and_disjoint()
    assert full.labels[label][0][:2] == (90, 11)
    narrow = RasterAnnotations(100, 70).render(result, layers)
    assert narrow.labels == full.labels
    assert narrow.labels[label][0][2] > 100
    assert (narrow.surface.makeImageSnapshot().toarray()[:, :, 3] ==
            full.surface.makeImageSnapshot().toarray()[:, :100, 3]).all()
    panned = RasterAnnotations(100, 70, offset=(-60, 0)).render(result, layers)
    panned.assert_labels_are_visible_and_disjoint()
    assert panned.labels == full.labels


@pytest.mark.usefixtures('isolate_window_project_root')
def test_source_raster_placement_is_independent_of_selection_in_manual_scope():
    from recognition_lab.app.main_window import MainWindow
    from recognition_lab.capture.frame import Frame

    window = MainWindow()
    for checkbox in window.automatic_visualization.values():
        checkbox.setChecked(False)
    window.set_frame(Frame(np.zeros((100, 200, 3), dtype=np.uint8), None, 'test'))
    result = RecognitionResult([Detection('timer', .9, (20, 25, 50, 45)),
                                Detection('game_content', .8, (20, 25, 75, 60))])
    window.recognition_controller.accept_result(result)
    window.layer_widgets['detections'].setChecked(True)
    selection = window.session.selection

    def render(index):
        selection.select(selection.snapshot.detection_id(index))
        window.redraw()
        raster = RasterAnnotations(200, 100)
        window.canvas.visualization(raster, 1, 1)
        return raster

    first, second = render(0), render(1)
    assert list(first.labels) == ['timer 0.90', 'game_content 0.80']
    assert first.labels == second.labels
    assert not np.array_equal(first.surface.makeImageSnapshot().toarray(),
                              second.surface.makeImageSnapshot().toarray())


def test_raster_crossing_preferred_origins_use_source_anchor_priority():
    upper = Detection('grid', .9, (20, 15, 80, 40))
    lower = Detection('grid', .8, (20, 30, 80, 60))
    layers = {'detections': True}

    def render(scale, detections):
        return RasterAnnotations(200, 160, scale=scale).render(RecognitionResult(detections), layers)

    for scale in (1, 2):
        upper_preferred = render(scale, [upper]).labels['grid 0.90'][0]
        lower_preferred = render(scale, [lower]).labels['grid 0.80'][0]
        assert (upper_preferred[1] > lower_preferred[1]) == (scale == 1)
        combined = render(scale, [lower, upper])
        combined.assert_labels_are_visible_and_disjoint()
        assert combined.labels['grid 0.90'][0] == upper_preferred
        lower_placed = combined.labels['grid 0.80'][0]
        assert lower_placed[1] >= upper_preferred[3]
        if scale == 2:
            assert lower_placed == lower_preferred
        panned = RasterAnnotations(80, 50, scale=scale, offset=(-20, 0))
        assert panned.render(RecognitionResult([lower, upper]), layers).labels == combined.labels


def test_zoomed_out_collision_uses_current_bounds():
    detections = [Detection('grid', .9, (20, 140, 80, 160)),
                  Detection('timer', .8, (120, 140, 180, 160))]
    layers = {'detection_labels': True}

    def render(scale, items):
        result = RecognitionResult(items)
        hits = []
        raster = RasterAnnotations(300, 135, scale=scale).render(
            result, layers, snapshot=ResultSnapshot(result), annotation_hits=hits,
        )
        return raster.labels, [hit.bounds for hit in hits]

    reference, _ = render(1, detections)
    assert reference['grid 0.90'][0][2] <= reference['timer 0.80'][0][0]

    preferred = render(.25, detections[1:])[0]['timer 0.80'][0]
    combined, (left_hit, right_hit) = render(.25, detections)
    left = combined['grid 0.90'][0]
    right = combined['timer 0.80'][0]
    assert left[0] < preferred[0] < left[2]
    assert left[1] == preferred[1]
    assert right[0] == preferred[0]
    assert right_hit[1] == left_hit[3]
    assert render(.25, detections[1:])[0]['timer 0.80'][0] == preferred


@pytest.fixture
def overlapping_preferred_positions(monkeypatch):
    from recognition_lab.viewer import rendering

    # Exercise compositing and hit testing with deliberately overlapping bounds.
    monkeypatch.setattr(rendering, 'place_annotations', lambda items: [item.preferred_origin for item in items])


def test_overlapping_annotations_preserve_paint_and_hit_order(overlapping_preferred_positions):
    left = Detection('grid', .9, (20, 140, 80, 160))
    right = Detection('timer', .8, (120, 140, 180, 160))
    layers = {'detections': True}

    def render(scale, detections, **kwargs):
        return RasterAnnotations(scale=scale, **kwargs).render(RecognitionResult(detections), layers)

    reference = render(1, [left, right], width=260, height=180)
    reference.assert_labels_are_visible_and_disjoint()
    assert reference.labels['grid 0.90'][0][2] <= reference.labels['timer 0.80'][0][0]
    far = render(.25, [left, right], width=130, height=100)
    left_rect, _ = far.labels['grid 0.90']
    right_rect, _ = far.labels['timer 0.80']
    assert left_rect[0] < right_rect[0] < left_rect[2]
    assert left_rect[1] == right_rect[1]
    assert far.labels['timer 0.80'] == render(.25, [right], width=130, height=100).labels['timer 0.80']
    pixels = far.surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    x, y = (int(value * .25 + 1) for value in right_rect[:2])
    assert x < left_rect[2] * .25
    assert pixels[y, x, 3] == pytest.approx(214, abs=1)
    result = RecognitionResult([left, right])
    snapshot = ResultSnapshot(result)
    hits = []
    transform = ViewportTransform(.25, -12, 4)
    panned = RasterAnnotations(70, 55, scale=transform.scale, dpr=2, offset=(-12, 4))
    panned.render(result, layers, snapshot=snapshot, annotation_hits=hits)
    assert panned.labels == far.labels
    assert [hit.identity for hit in hits] == [snapshot.detection_id(i) for i in (0, 1)]

    # The point verified against the painted background above is in both hit areas.
    source_point = (x / .25, y / .25)
    logical_point = transform.to_viewport(*source_point)
    assert hit_annotation(hits[:1], snapshot, *source_point) == hits[0]
    assert hit_annotation(hits, snapshot, *transform.to_image(*logical_point)) == hits[1]


@pytest.mark.parametrize('count', [1, 2, 3])
def test_raster_annotation_opacity_multiplies_once_per_overlap_and_composites_as_a_group(count, overlapping_preferred_positions):
    detections = [Detection('timer', .9 - i / 10, (20 + 80*i, 140, 80 + 80*i, 160))
                  for i in range(count)]
    result = RecognitionResult(detections)
    layers = {'detection_labels': True}

    def raster(scale, overlap_opacity):
        return RasterAnnotations(340, 180, scale=scale).render(
            result, layers, annotation_opacity=.5, overlap_opacity=overlap_opacity,
        )

    far = raster(.25, .5)
    assert far.labels == raster(.25, 1).labels
    # The scanline crosses only solid padding. Each annotation contributes one layer.
    pixels = far.surface.makeImageSnapshot().toarray()
    rects = [rect for rect, _ in far.labels.values()]
    for x in range(7, 58):
        if any(abs(x - edge * .25) < 2 for left, _, right, _ in rects for edge in (left, right)):
            continue
        covering = sum(left * .25 < x < right * .25 for left, _, right, _ in rects)
        alpha = 128 if count == 1 else 64
        assert pixels[17, x, 3] == pytest.approx(255 * (1 - (1 - alpha / 255)**covering), abs=1)
    # Glyphs and their antialiasing must leave the same alpha as the background.
    assert np.all(pixels[18:32, 7:22, 3] == (128 if count == 1 else 64))

    near = raster(1, 0)
    assert len(near.labels) == count
    for (x, y, _, _), _ in near.labels.values():
        assert near.surface.makeImageSnapshot().toarray()[int(y) + 1, int(x) + 1, 3] == 128


@pytest.mark.parametrize('opacity,overlap', [(0, 1), (1, 0)])
def test_transparent_annotations_leave_no_pixels_or_hits(opacity, overlap, overlapping_preferred_positions):
    result = RecognitionResult([Detection('grid', .9, (20, 140, 80, 160)),
                                Detection('timer', .8, (120, 140, 180, 160))])
    snapshot = ResultSnapshot(result)
    hits = []
    raster = RasterAnnotations(130, 100, scale=.25).render(
        result, {'detection_labels': True}, snapshot=snapshot, annotation_hits=hits,
        annotation_opacity=opacity, overlap_opacity=overlap,
    )
    assert not raster.surface.makeImageSnapshot().toarray().any()
    assert hits == []
    assert hit_annotation(hits, snapshot, 125, 75) is None


def test_hidden_detection_labels_do_not_fade_overlapping_numeric_annotation(overlapping_preferred_positions):
    grid = Detection('grid', .9, (20, 216, 80, 236))
    timer = Detection('timer', .8, (120, 100, 180, 180))
    result = RecognitionResult([grid, timer])
    snapshot = ResultSnapshot(result)
    grid_id = snapshot.detection_id(0)
    numeric_id = ResultId(grid_id.snapshot, 'numeric', 1)
    numeric_text = '12345678'

    def render(scale, labels):
        hits = []
        raster = RasterAnnotations(400, 270, scale=scale).render(
            result, {'detection_labels': labels, 'numeric': True}, ((1, numeric_text),),
            snapshot=snapshot, annotation_hits=hits,
        )
        return raster, {hit.identity: hit.bounds for hit in hits}

    _, reference = render(1, True)
    assert reference[grid_id][2] <= reference[numeric_id][0]

    scale = .25
    visible, visible_hits = render(scale, True)
    hidden, hidden_hits = render(scale, False)
    assert set(hidden_hits) == {numeric_id}
    assert list(hidden.labels) == [numeric_text]

    grid_left, grid_top, grid_right, grid_bottom = visible.labels['grid 0.90'][0]
    left, top, right, bottom = visible.labels[numeric_text][0]
    assert max(left, grid_left) < min(right, grid_right)
    assert max(top, grid_top) < min(bottom, grid_bottom)
    assert top == timer.box[3]

    # Sample the numeric background to the right of the grid's entire painted label.
    x = int((max(left, visible_hits[grid_id][2]) + right) * scale / 2)
    y = int(top * scale) + 1
    point = ((x + .5) / scale, (y + .5) / scale)
    assert left < point[0] < right and top < point[1] < bottom
    assert all(not (l <= point[0] < r and t <= point[1] < b)
               for identity, (l, t, r, b) in visible_hits.items() if identity != numeric_id)
    assert visible.surface.makeImageSnapshot().toarray()[y, x, 3] == round(255 * .6)

    left, top, right, bottom = hidden.labels[numeric_text][0]
    assert bottom == timer.box[1]
    x = int((left + right) * scale / 2)
    y = int(top * scale) + 1
    assert hidden.surface.makeImageSnapshot().toarray()[y, x, 3] == 255


def test_annotation_opacity_leaves_vector_and_desktop_rendering_independent():
    result = RecognitionResult([Detection('timer', .9, (20, 45, 80, 65))])
    layers = {'detections': True, 'numeric': True}

    def raster(*, dpr=None, opacity=1):
        surface = skia.Surface(140, 100)
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        draw(canvas, result, layers, RecognitionStyle(opacity=.5), dpr=dpr,
             numeric_labels=((0, '123'),), image_size=(140, 100),
             annotation_opacity=opacity, overlap_opacity=opacity)
        return surface.makeImageSnapshot().toarray()

    assert np.array_equal(raster(opacity=0), raster())
    visible, hidden = raster(dpr=1), raster(dpr=1, opacity=0)
    assert visible[27, 21, 3] == 255 and hidden[27, 21, 3] == 0
    assert np.array_equal(visible[45:65], hidden[45:65])
    assert hidden[45, 20, 3] > 0


@pytest.mark.parametrize('boxes', [False, True])
@pytest.mark.parametrize('labels', [False, True])
@pytest.mark.parametrize('numeric,inspection', [(False, False), (True, False), (False, True), (True, True)])
def test_detection_vectors_and_annotations_render_independently(boxes, labels, numeric, inspection, monkeypatch):
    from recognition_lab.viewer import rendering

    box = (30, 60, 90, 90)
    result = RecognitionResult([Detection('timer', .9, box)])
    snapshot = ResultSnapshot(result)
    hits = []
    submitted = []
    place = rendering.place_annotations

    def capture_placement(items):
        submitted.extend(items)
        return place(items)

    monkeypatch.setattr(rendering, 'place_annotations', capture_placement)
    raster = RasterAnnotations(180, 140)
    layers = {'detections': boxes, 'detection_labels': labels, 'numeric': numeric}
    if inspection:
        rendering.draw_inspection_outlines(raster, result, (), 'Source image', layers, RecognitionStyle(), 1)
    raster.render(
        result, layers,
        ((0, '123'),), snapshot=snapshot, annotation_hits=hits,
    )
    expected = (['timer 0.90'] if labels else []) + (['123'] if numeric else [])
    assert [item.text for item in submitted] == expected
    assert list(raster.labels) == expected
    raster.assert_labels_are_visible_and_disjoint()
    pixels = raster.surface.makeImageSnapshot().toarray(colorType=skia.ColorType.kRGBA_8888_ColorType)
    stroke_alpha = pixels[75, 30, 3]
    if boxes:
        assert stroke_alpha == 255
    elif inspection:
        assert stroke_alpha == 128  # Half pixel coverage of an opaque stroke.
    else:
        assert stroke_alpha == 0

    assert [hit.identity.kind for hit in hits] == (
        (['detection'] if labels else []) + (['numeric'] if numeric else [])
    )
    # The label's source anchor and rendered origin remain the same in both box states.
    if labels:
        assert submitted[0].anchor_y == box[1]
        assert raster.labels['timer 0.90'][0][:2] == (30, 41)
        assert hit_annotation(hits, snapshot, 32, 43) == hits[0]
    else:
        assert hit_annotation(hits, snapshot, 32, 43) is None


def test_high_zoom_detection_toggle_preserves_separated_geometry_label():
    from types import SimpleNamespace

    from recognition_lab.recognition.results import GeometryResult

    candidate = SimpleNamespace(x_edges=np.array([1.125, 2.125]), y_edges=np.array([23.125, 24.125]))
    compact = SimpleNamespace(candidate_geometry=candidate, accepted=True, status='accepted', final_lattice=None)
    result = RecognitionResult([Detection('grid', .9, (1.125, 18.5, 2.125, 24.125))],
                               [GeometryResult(0, None, compact)])
    snapshot = ResultSnapshot(result)

    def render(detection_labels, grids=True):
        hits = []
        raster = RasterAnnotations(380, 100, scale=64)
        scope = None
        if not grids:
            from recognition_lab.viewer.visualization_scope import VisualizationScope
            scope = VisualizationScope(grids=())
        raster.render(result, {'detection_labels': detection_labels}, scope=scope,
                      style=RecognitionStyle(mode='image'), snapshot=snapshot, annotation_hits=hits)
        return {hit.identity.kind: hit.bounds for hit in hits}

    preferred = render(False)['geometry']
    detection = render(True, grids=False)['detection']
    assert preferred[2] > detection[0]
    assert preferred[3] < detection[1]
    assert render(True)['geometry'] == preferred
    assert render(False)['geometry'] == preferred


@pytest.mark.parametrize('dpr', [1, 2])
def test_screen_space_high_zoom_keeps_separated_grid_and_geometry_at_preferred_positions(dpr):
    from types import SimpleNamespace

    from recognition_lab.recognition.results import GeometryResult

    candidate = SimpleNamespace(x_edges=np.linspace(10, 30, 19), y_edges=np.linspace(11.25, 30, 15))
    compact = SimpleNamespace(candidate_geometry=candidate, accepted=True, status='accepted', final_lattice=None)
    detection = Detection('grid', .99, (11.1875, 10, 30, 30))
    result = RecognitionResult([detection], [GeometryResult(0, None, compact)])
    snapshot = ResultSnapshot(result)

    def render(labels):
        hits = []
        raster = RasterAnnotations(1250 // dpr, 1000 // dpr, scale=64 / dpr, dpr=dpr)
        raster.render(result, {'detection_labels': labels}, style=RecognitionStyle('screen'),
                      snapshot=snapshot, annotation_hits=hits)
        raster.assert_labels_are_visible_and_disjoint()
        return raster.labels, {hit.identity.kind: hit.bounds for hit in hits}

    geometry = '14×18 accepted board board: accepted'
    preferred, preferred_hits = render(False)
    combined, hits = render(True)
    assert preferred[geometry][0][:2] == (10, 11.25 - (4 + 19 * dpr) / 64)
    assert combined[geometry] == preferred[geometry]
    assert hits['geometry'] == preferred_hits['geometry']
    assert hits['detection'][2] > hits['geometry'][0]
    assert hits['detection'][3] <= hits['geometry'][1]
    assert render(False) == (preferred, preferred_hits)


@pytest.mark.parametrize('mode,scale,dpr', [('screen', .5, 2), ('screen', 1, 1), ('screen', 4, 2),
                                            ('image', .5, 2), ('image', 1, 1), ('image', 4, 2),
                                            ('screen', 64, 1), ('screen', 32, 2)])
def test_genuine_annotation_collision_clears_bounds_in_both_sizing_modes(mode, scale, dpr):
    box = (10.25, 50.125, 25, 60)
    first, second = Detection('grid', .9, box), Detection('grid', .8, box)

    def render(detections):
        result = RecognitionResult(detections)
        hits = []
        raster = RasterAnnotations(900 // dpr, 450 // dpr, scale=scale, dpr=dpr,
                                   offset=(0, 90 - box[1] * scale))
        raster.render(result, {'detection_labels': True}, style=RecognitionStyle(mode),
                      snapshot=ResultSnapshot(result), annotation_hits=hits)
        raster.assert_labels_are_visible_and_disjoint()
        return [hit.bounds for hit in hits]

    preferred, = render([second])
    earlier, later = render([first, second])
    assert earlier[0] <= preferred[0] < earlier[2]
    assert earlier[1] < preferred[3] and preferred[1] < earlier[3]
    assert later[1] == pytest.approx(earlier[3])
    assert later[0] == preferred[0]
    assert render([second]) == [preferred]
