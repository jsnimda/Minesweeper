from recognition_lab.capture.frame import Frame
from types import SimpleNamespace

import numpy as np
from PIL import Image

from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.viewer.content import ViewerContent
from tests.support.cells import cell_pipeline, grids_result, publish, recognition
from recognition_lab.viewer.viewport import ViewportTransform


def test_source_and_board_viewport_states_and_no_replacement_for_same_result():

    class Choice:
        def __init__(self, text):
            self.text = text

        def currentText(self):
            return self.text

    class Label:
        def setText(self, value):
            self.text = value

        def setToolTip(self, value):
            self.tooltip = value

        def clear(self):
            self.text = ""

        def hide(self):
            pass

    class Canvas:
        def __init__(self):
            self.image_size = (100, 100)
            self.transform = ViewportTransform(2, 7, 9)
            self.mode = "manual"
            self.tracked_dpr = 1.0
            self.calls = 0

        def width(self):
            return 400

        def height(self):
            return 300

        def set_image(self, image):
            self.calls += 1
            self.image_size = image.size if image is not None else None
            self.transform = ViewportTransform()
            self.mode = "fit"

        def set_transform(self, transform):
            self.transform = transform
            self.mode = "manual"

        def fit(self):
            self.mode = "fit"

    state = RecognitionSelection()
    frame = Frame(np.array(Image.new("RGB", (100, 100))), None, "test")
    canvas = Canvas()
    reconstructed = Image.new("RGB", (64, 32))
    content = ViewerContent(SimpleNamespace(selection=state, frame=frame), canvas,
                           Choice("Source image"), Label(), Label(), Label(), Label())
    content._cell_cache = SimpleNamespace(
        get=lambda result, build: reconstructed if result is not None and build else None)
    content._view_key = ("source", id(frame))
    content.kind = "source"
    content.update()
    assert canvas.calls == 0
    assert canvas.transform == ViewportTransform(2, 7, 9)
    assert content.image_status.text == "Screenshot: 100 × 100"

    board = SimpleNamespace(rows=1, columns=2, extraction_valid=np.array([[True, False]]),
                            x_edges=[0, 4, 8], y_edges=[0, 4])
    result = grids_result(board)
    state.bind_cell_context(lambda: frame.image, cell_pipeline())
    state.replace(result, fallback_to_first_grid=True)
    publish(state, recognition(frame.image, result, result.grids[0], board))
    content.content_mode.text = "Recognized board"
    content.update()
    assert content.kind == "board" and canvas.image_size == (64, 32)
    assert canvas.calls == 1
    assert content.image_status.text == "Board: 64 × 32"
    assert "1 valid, 1 invalid" in content.content_label.text
    canvas.set_transform(ViewportTransform(3, 13, 17))
    assert state.select_cell(0, 1)
    content.update()
    assert canvas.calls == 1 and canvas.transform == ViewportTransform(3, 13, 17)

    content.content_mode.text = "Source image"
    content.update()
    assert canvas.calls == 2 and canvas.transform == ViewportTransform(2, 7, 9)
    content.content_mode.text = "Recognized board"
    content.update()
    assert canvas.calls == 3 and canvas.transform == ViewportTransform(3, 13, 17)

    state.clear_cells()
    content.update()
    assert canvas.calls == 4 and canvas.image_size is None
    assert "unavailable" in content.content_label.text
    content.update()
    assert canvas.calls == 4


def test_observation_and_mask_viewports_preserve_navigation_and_reject_stale_selection():
    from tests.support.observations import example, nodes

    class Canvas:
        image_size = None
        transform = ViewportTransform()
        mode = 'fit'
        tracked_dpr = 1.0
        calls = 0

        def width(self): return 400
        def height(self): return 300
        def fit(self): self.mode = 'fit'
        def set_image(self, image):
            self.calls += 1
            self.image = image
            self.image_size = None if image is None else image.size
            self.transform = ViewportTransform()
            self.mode = 'fit'
        def set_transform(self, transform):
            self.transform = transform
            self.mode = 'manual'

    class Label:
        def setText(self, text): self.text = text
        def setToolTip(self, text): pass
        def clear(self): pass
        def hide(self): pass

    result, trials, boundary = example()
    state = RecognitionSelection(); state.replace(result)
    trial = nodes(state.snapshot)['preliminary'].children[0].id
    retry = nodes(state.snapshot)['observations'].children[1].id
    state.select(trial)
    choice = SimpleNamespace(text='Observation input')
    choice.currentText = lambda: choice.text
    canvas = Canvas()
    session = SimpleNamespace(selection=state, frame=Frame(np.array(Image.new('RGB', (200, 200))), None, 'test'))
    content = ViewerContent(session, canvas, choice, Label(), Label(), Label(), Label())
    update = content.update
    update()
    assert canvas.image is trials[0].prepared.image
    assert content.image_status.text == 'Model input: 40 × 40'
    assert canvas.calls == 1
    transform = ViewportTransform(2, 7, 9)
    canvas.set_transform(transform)
    update()
    assert canvas.calls == 1 and canvas.transform == transform
    choice.text = 'Known mask'; update()
    assert np.array_equal(np.asarray(canvas.image)[:, :, 0] == 255, trials[0].prepared.known_mask)
    mask_transform = ViewportTransform(3, 13, 17)
    canvas.set_transform(mask_transform)
    state.select(retry); update()
    assert canvas.transform == mask_transform
    assert np.array_equal(np.asarray(canvas.image)[:, :, 0] == 255, boundary.observations[1].prepared.known_mask)
    choice.text = 'Observation input'; update()
    assert canvas.transform == transform and canvas.image is boundary.observations[1].prepared.image
    state.replace(result, geometry_update=True); update()
    assert canvas.image is None and 'Select a trial or observation' in content.content_label.text
    assert not state.select(retry)
    update()
    assert canvas.image is None
