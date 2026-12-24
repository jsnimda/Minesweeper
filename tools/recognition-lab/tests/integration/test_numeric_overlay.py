import numpy as np
"""Numeric overlays use only current recognition results and source coordinates."""
from dataclasses import replace

import pytest
import skia
from PySide6.QtWidgets import QApplication

from recognition_lab.viewer.rendering import (RecognitionStyle, current_numeric_labels, draw,
                                       numeric_label_position)
from recognition_lab.recognition.results import Detection, NumericFailure, RecognitionResult
from recognition_lab.app.main_window import MainWindow
from recognition_lab.viewer.viewport import ViewportTransform
from recognition_lab.recognition.state import ResultId, ResultSnapshot
from tests.support.numeric import make_window, value


pytestmark = pytest.mark.usefixtures('isolate_window_project_root')


class Canvas:
    def __init__(self, transform=ViewportTransform()):
        self.transform = transform
        self.rectangles = []
        self.strings = []

    def drawRect(self, rect, paint):
        self.rectangles.append((rect.left(), rect.top(), rect.right(), rect.bottom()))

    def drawString(self, text, x, y, font, paint):
        self.strings.append((text, self.transform.to_viewport(x, y)))

    def saveLayerAlpha(self, *args):
        return 0

    def restoreToCount(self, *args):
        pass


def labels(window):
    return current_numeric_labels(window.session.selection, window.session.frame.image, window.pipeline)


def test_current_results_are_ordered_literal_and_failure_safe():
    window, _ = make_window()
    state = window.session.selection
    timer, counter = value(window, 0), value(window, 1)
    timer.inference.text, counter.inference.text = '-00:01', ''
    state.numeric_results.update({1: counter, 0: timer, 2: NumericFailure(window.session.result.detections[2], 'error', 'details')})
    assert labels(window) == ((0, '-00:01'), (1, ''))
    canvas = Canvas()
    draw(canvas, window.session.result, {'numeric': True}, RecognitionStyle(), 1, 1, labels(window), (200, 100))
    assert [text for text, _ in canvas.strings] == ['-00:01', '(empty prediction)']
    assert len(canvas.rectangles) == 2
    canvas = Canvas()
    draw(canvas, window.session.result, {'numeric': False}, RecognitionStyle(), 1, 1, labels(window), (200, 100))
    assert not canvas.strings and not canvas.rectangles
    del state.numeric_results[1]
    state.numeric_results[0] = NumericFailure(timer.detection, 'failed', 'details')
    assert labels(window) == ()


@pytest.mark.parametrize('change', ['frame', 'numeric_model', 'detection_model', 'index', 'detection', 'unload_numeric', 'unload_detector'])
def test_stale_labels_are_rejected(change):
    window, _ = make_window()
    prediction = value(window, 0)
    window.session.selection.numeric_results[0] = prediction
    if change == 'frame': window.session._frame = replace(window.session.frame, image=window.session.frame.image.copy())
    elif change == 'numeric_model': window.pipeline.numeric_id += 1
    elif change == 'detection_model': window.pipeline.yolo_id += 1
    elif change == 'index': window.session.selection.numeric_results[0] = replace(prediction, detection_index=1)
    elif change == 'detection':
        window.session.selection.numeric_results[0] = replace(prediction, detection=window.session.result.detections[1])
    elif change == 'unload_numeric': window.pipeline.numeric = None
    else: window.pipeline.yolo = None
    assert labels(window) == ()


def test_selection_geometry_update_and_replacement_lifecycle():
    window, _ = make_window()
    state, original = window.session.selection, window.session.result
    state.numeric_results[0] = value(window, 0)
    state.select(state.snapshot.detection_id(1))
    assert labels(window) == ((0, '007'),)
    original.publish_detection(window.session.frame)
    updated = RecognitionResult().reuse_detection(original.detection_result)
    state.replace(updated, geometry_update=True)
    assert labels(window) == ((0, '007'),)
    state.replace(RecognitionResult(list(updated.detections), detection_provenance=updated.detection_provenance))
    assert labels(window) == ()


def test_label_boundary_and_existing_detection_label_avoidance():
    assert numeric_label_position((95, 0, 100, 10), 30, 12, (100, 80), ()) == (70, 10)
    assert numeric_label_position((5, 70, 20, 80), 30, 12, (100, 80), ()) == (5, 58)
    assert numeric_label_position((5, 20, 20, 30), 30, 10, (100, 80), ((5, 30, 35, 40),)) == (5, 10)


@pytest.mark.parametrize('transform', [ViewportTransform(1, 0, 0), ViewportTransform(2, 17, -11),
                                       ViewportTransform(.5, -8, 25)])
def test_labels_follow_viewport_transform(transform):
    result = RecognitionResult([Detection('timer', .9, (40, 30, 80, 40))])
    canvas = Canvas(transform)
    draw(canvas, result, {'numeric': True}, RecognitionStyle('image'), transform.scale, 1,
         ((0, '00:01'),), (400, 200))
    assert canvas.strings[0] == ('00:01', transform.to_viewport(43, 27))


def test_detection_layer_and_numeric_layer_are_independent():
    result = RecognitionResult([Detection('timer', .9, (40, 30, 80, 40))])
    canvas = Canvas()
    draw(canvas, result, {'detections': True, 'numeric': True}, RecognitionStyle(), 1, 1,
         ((0, '001'),), (400, 200))
    assert [item[0] for item in canvas.strings] == ['timer 0.90', '001']
    detection_label, numeric_label = canvas.rectangles[1], canvas.rectangles[2]
    assert numeric_label[1] == 40 and detection_label[3] <= 30
    canvas = Canvas()
    draw(canvas, result, {'detections': True, 'numeric': False}, RecognitionStyle(), 1, 1,
         ((0, '001'),), (400, 200))
    assert [item[0] for item in canvas.strings] == ['timer 0.90']


def test_source_numeric_anchor_tracks_effective_detection_label_visibility():
    result = RecognitionResult([Detection('timer', .9, (40, 30, 80, 40))])
    labels = ((0, '001'),)
    for layers, expected_top in (
            ({'numeric': True, 'detection_labels': True, 'detections': False}, 40),
            ({'numeric': True, 'detection_labels': False, 'detections': True}, 30 - 19),
            ({'numeric': True, 'detection_labels': False, 'detections': False}, 30 - 19)):
        canvas = Canvas()
        draw(canvas, result, layers, RecognitionStyle(), 1, 1, labels, (400, 200))
        numeric_background = canvas.rectangles[-1]
        assert numeric_background[1] == expected_top
        if expected_top == 40:
            assert numeric_background[1] == result.detections[0].box[3]
        else:
            assert numeric_background[3] == result.detections[0].box[1]


def test_interactive_numeric_anchor_keeps_priority_at_all_opacities():
    grid = Detection('grid', .9, (80, 216, 110, 236))
    timer = Detection('timer', .8, (120, 100, 180, 180))
    result = RecognitionResult([grid, timer])
    snapshot = ResultSnapshot(result)
    grid_id = snapshot.detection_id(0)
    numeric_id = ResultId(grid_id.snapshot, 'numeric', 1)
    numeric_text = '12345678'

    def render(annotation_opacity, overlap_opacity):
        canvas = Canvas()
        hits = []
        draw(canvas, result, {'numeric': True, 'detection_labels': True},
             RecognitionStyle(), .25, 1, ((1, numeric_text),), (600, 600),
             snapshot=snapshot, annotation_hits=hits, annotation_opacity=annotation_opacity,
             overlap_opacity=overlap_opacity)
        backgrounds = {text: rect for (text, _), rect in zip(canvas.strings, canvas.rectangles, strict=True)}
        return backgrounds, {hit.identity: hit.bounds for hit in hits}

    backgrounds, hits = render(1, 1)
    numeric_background = backgrounds[numeric_text]
    assert numeric_background[1] == timer.box[3]
    left, top, right, bottom = hits[numeric_id]
    grid_left, grid_top, grid_right, grid_bottom = hits[grid_id]
    assert max(left, grid_left) < min(right, grid_right)
    assert bottom == grid_top

    for annotation_opacity, overlap_opacity in ((1, .2), (.35, 1), (.35, .8)):
        changed_backgrounds, changed_hits = render(annotation_opacity, overlap_opacity)
        assert changed_backgrounds[numeric_text] == numeric_background
        assert changed_hits[numeric_id] == hits[numeric_id]

    assert render(1, 0) == (backgrounds, hits)
    assert render(0, 1) == ({}, {})


def test_numeric_controls_are_independent_and_default_on(monkeypatch, tmp_path):
    monkeypatch.setattr('recognition_lab.app.main_window.PROJECT_ROOT', tmp_path)
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        source, desktop = window.layer_widgets['numeric'], window.overlay_layer_widgets['numeric']
        assert source.isChecked() and desktop.isChecked()
        selected = window.session.selection.selected
        source.setChecked(False)
        assert desktop.isChecked() and window.layer_widgets['detections'].isChecked()
        desktop.setChecked(False)
        assert window.overlay_layer_widgets['detections'].isChecked()
        assert window.session.selection.selected is selected and not window.session.selection.numeric_results
    finally:
        window.close()
        app.processEvents()


def test_standalone_completion_updates_overlay_and_preserves_other_results():
    window, pending = make_window()
    first = value(window, 0)
    window.session.selection.numeric_results[0] = first
    window.session.selection.select(window.session.selection.snapshot.detection_id(1))
    window.recognition_controller.run_numeric()
    second = value(window, 1)
    second.inference.text = '00:09'
    pending.pop()[1](second)
    assert labels(window) == ((0, '007'), (1, '00:09'))
    window.session.selection.clear_numeric()
    assert labels(window) == ()


def test_labels_draw_on_skia_surface_without_inference():
    result = RecognitionResult([Detection('timer', .9, (40, 30, 80, 40))])
    surface = skia.Surface(200, 100)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorTRANSPARENT)
    draw(canvas, result, {'numeric': True}, RecognitionStyle(), 1, 1,
         ((0, '001'),), (200, 100))
    assert surface.makeImageSnapshot().toarray()[:, :, 3].max() > 0


def test_window_overlay_provider_tracks_frame_labels_model_layers_and_opacity(monkeypatch):
    from PIL import Image
    from recognition_lab.app import main_window
    from recognition_lab.capture.frame import Frame
    from recognition_lab.recognition.results import DesktopMapping

    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    try:
        fixture, _ = make_window()
        image = fixture.session.frame.image
        mapping = DesktopMapping(-5.5, 2.5, 20, 10, 40, 20)
        window.set_frame(Frame(image, mapping, 'mapped'))
        window.pipeline.numeric, window.pipeline.numeric_id = object(), 22
        window.pipeline.yolo, window.pipeline.yolo_id = object(), 11
        window.recognition_controller.accept_result(fixture.session.result)
        window.session.selection.numeric_results[0] = value(window, 0)
        calls = []

        def validated_labels(*args):
            calls.append(args)
            return current_numeric_labels(*args)

        monkeypatch.setattr(main_window, 'current_numeric_labels', validated_labels)
        window.overlay.show_frame()
        assert (window.session.selection, image, window.pipeline) in calls
        state = window.overlay_state()
        assert state.mapping is mapping and state.image_size == (40, 20)
        assert state.result is fixture.session.result and state.numeric_labels == ((0, '007'),)
        assert state.layers['numeric'] and state.opacity == .8
        window.overlay_layer_widgets['numeric'].setChecked(False)
        window.opacity.setValue(.5)
        window.pipeline.numeric_id += 1
        state = window.overlay_state()
        assert state.numeric_labels == () and not state.layers['numeric'] and state.opacity == .5
        assert abs(window.overlay.windowOpacity() - .5) < .01
        window.set_frame(Frame(np.array(Image.new('RGB', (20, 20))), None, 'replacement'))
        assert not window.overlay.isVisible() and window.overlay_state() is None
        with pytest.raises(ValueError, match='no verified desktop mapping'):
            window.overlay.show_frame()
    finally:
        window.close()
        app.processEvents()
