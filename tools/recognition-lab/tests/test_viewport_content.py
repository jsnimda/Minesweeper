from types import SimpleNamespace

import numpy as np
from PIL import Image

from recognition_lab.recognition_state import RecognitionSelection
from recognition_lab.viewport import ViewportTransform


def test_source_and_board_viewport_states_and_no_replacement_for_same_result():
    from recognition_lab.ui import MainWindow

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
