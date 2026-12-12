from types import SimpleNamespace

import numpy as np
from PIL import Image

from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.viewer.viewport import ViewportTransform


def test_source_and_board_viewport_states_and_no_replacement_for_same_result():
    from recognition_lab.app.main_window import MainWindow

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
            self._dpr = 1.0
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
    frame = SimpleNamespace(image=Image.new("RGB", (100, 100)))
    canvas = Canvas()
    reconstructed = Image.new("RGB", (64, 32))
    window = SimpleNamespace(
        content_mode=Choice("Source image"),
        recognition=state,
        _cell_cache=SimpleNamespace(
            get=lambda result, build: reconstructed if result is not None and build else None,
        ),
        _view_key=("source", id(frame)),
        _view_kind="source",
        _view_states={},
        frame=frame,
        canvas=canvas,
        content_label=Label(),
        legend_label=Label(),
        image_status=Label(),
    )
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 0
    assert canvas.transform == ViewportTransform(2, 7, 9)
    assert window.image_status.text == "Screenshot: 100 × 100"

    board = SimpleNamespace(rows=1, columns=2, extraction_valid=np.array([[True, False]]))
    state.cell_result = SimpleNamespace(board=board)
    window.content_mode.text = "Recognized board"
    MainWindow.update_viewer_content(window)
    assert window._view_kind == "board" and canvas.image_size == (64, 32)
    assert canvas.calls == 1
    assert window.image_status.text == "Board: 64 × 32"
    assert "1 valid, 1 invalid" in window.content_label.text
    canvas.set_transform(ViewportTransform(3, 13, 17))
    assert state.select_cell(0, 1)
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 1 and canvas.transform == ViewportTransform(3, 13, 17)

    window.content_mode.text = "Source image"
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 2 and canvas.transform == ViewportTransform(2, 7, 9)
    window.content_mode.text = "Recognized board"
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 3 and canvas.transform == ViewportTransform(3, 13, 17)

    state.clear_cells()
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 4 and canvas.image_size is None
    assert "unavailable" in window.content_label.text
    MainWindow.update_viewer_content(window)
    assert canvas.calls == 4


def test_observation_and_mask_viewports_preserve_navigation_and_reject_stale_selection():
    from recognition_lab.app.main_window import MainWindow
    from test_observation_explorer import example, nodes

    class Canvas:
        image_size = None
        transform = ViewportTransform()
        mode = 'fit'
        _dpr = 1.0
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
    window = SimpleNamespace(content_mode=choice, recognition=state, canvas=canvas,
                             frame=SimpleNamespace(image=Image.new('RGB', (200, 200))),
                             _cell_cache=SimpleNamespace(get=lambda result, build: None),
                             _view_key=None, _view_kind=None, _view_states={},
                             content_label=Label(), legend_label=Label(), image_status=Label())
    update = lambda: MainWindow.update_viewer_content(window)
    update()
    assert canvas.image is trials[0].prepared.image
    assert window.image_status.text == 'Model input: 40 × 40'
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
    assert canvas.image is None and 'Select a trial or observation' in window.content_label.text
    assert not state.select(retry)
    update()
    assert canvas.image is None
