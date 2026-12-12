from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from PySide6.QtWidgets import QApplication
from numeric_recognition.labels import CHARACTERS, CTC_BLANK_INDEX, NUM_CLASSES

from recognition_lab.diagnostics.numeric_diagnostics import FrameCanvas, NumericDiagnostics, frame_diagnostics
from recognition_lab.recognition.results import NumericFailure
from recognition_lab.inspection.inspector_controller import inspection_content
from test_numeric_lifecycle import make_window, value


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def inference(width, path=None, text='00'):
    path = tuple(path if path is not None else [CTC_BLANK_INDEX] * width)
    logits = torch.arange(width * NUM_CLASSES, dtype=torch.float32).reshape(width, NUM_CLASSES) / 10
    return SimpleNamespace(input_image=Image.new('RGB', (width, 8), (23, 45, 67)), input_size=(width, 8),
                           frame_logits=logits, frame_path=path, text=text)


def test_softmax_vocabulary_and_repeated_blank_frames():
    frames = inference(5, [0, 0, CTC_BLANK_INDEX, 0, 1], '001')
    data = frame_diagnostics(frames)
    assert data.tokens == (*CHARACTERS, 'blank') and data.path == frames.frame_path
    assert torch.allclose(data.probabilities, torch.softmax(frames.frame_logits, dim=1))
    assert torch.allclose(data.probabilities.sum(dim=1), torch.ones(5))
    assert data.tokens[data.path[2]] == 'blank' and data.text == '001'


@pytest.mark.parametrize('width', [1, 17, 240])
def test_variable_input_alignment_and_empty_text(width, app):
    frames = inference(width, text='')
    data = frame_diagnostics(frames)
    canvas = FrameCanvas(); canvas.set_data(data)
    assert canvas.image.width() == width
    assert canvas.width() == canvas.LEFT + width * canvas.COLUMN
    assert canvas.frame_rect(width - 1).right() == canvas.width()
    assert canvas.frame_rect(0).left() == canvas.LEFT
    assert data.text == '' and all(data.tokens[i] == 'blank' for i in data.path)
    assert canvas.image.pixelColor(0, 0).getRgb()[:3] == (23, 45, 67)


def test_bad_frame_dimensions_are_rejected():
    frames = inference(3); frames.frame_path = (1,)
    with pytest.raises(ValueError, match='dimensions'):
        frame_diagnostics(frames)


def test_widget_selection_clear_and_no_inference(app, monkeypatch):
    monkeypatch.setattr('numeric_recognition.inference.recognize_numeric', lambda *a: pytest.fail('inference rerun'))
    panel = NumericDiagnostics()
    first, second = SimpleNamespace(inference=inference(3, text='007')), SimpleNamespace(inference=inference(5, text=''))
    panel.set_result(first)
    assert panel.summary.text() == 'Decoded transcription: 007' and len(panel.canvas.data.path) == 3
    panel.set_result(second)
    assert '(empty prediction)' in panel.summary.text() and len(panel.canvas.data.path) == 5
    panel.set_result(None)
    assert panel.canvas.data is None and panel.canvas.image is None and panel.scroll.isHidden()
    assert '007' not in panel.summary.text()


def test_status_for_model_unattempted_empty_failure_and_non_numeric():
    window, _ = make_window()
    def properties():
        return inspection_content(window.session, window.pipeline)[0][-1]
    assert properties().properties[0].value == 'Not yet recognized'
    window.pipeline.numeric = None
    assert properties().properties[0].value == 'No numeric model loaded'
    window.pipeline.numeric = object()
    prediction = value(window, 0); prediction.inference.text = ''
    window.session.selection.numeric_results[0] = prediction
    assert properties().properties[-1].value == 'Recognized (empty transcription)'
    window.session.selection.numeric_results[0] = NumericFailure(prediction.detection, 'ValueError: invalid crop', 'trace')
    assert [p.value for p in properties().properties] == ['Failed', 'ValueError: invalid crop']
    window.session.selection.select(window.session.selection.snapshot.detection_id(2))
    assert all(section.title != 'Numeric recognition' for section in inspection_content(window.session, window.pipeline)[0])


def test_standalone_failure_replaces_prediction_only_if_current():
    window, pending = make_window()
    from recognition_lab.app.operations import Operation
    warnings = []
    controller = window.recognition_controller
    controller.warn = lambda *args: warnings.append(args)
    operation = Operation(1, 'numeric recognition', True, lambda value: None)
    first, other = value(window, 0), value(window, 1)
    window.session.selection.numeric_results.update({0: first, 1: other})
    window.recognition_controller.run_numeric()
    controller.handle_failure(operation, 'ValueError: bad crop', 'trace')
    assert isinstance(window.session.selection.numeric_results[0], NumericFailure)
    assert window.session.selection.numeric_results[1] is other
    window.recognition_controller.run_numeric()
    window.session.selection.select(window.session.selection.snapshot.detection_id(1))
    controller.handle_failure(operation, 'RuntimeError: stale', 'trace')
    assert window.session.selection.numeric_results[0].error == 'ValueError: bad crop'
    assert warnings == [('numeric recognition failed', 'ValueError: bad crop'),
                        ('numeric recognition failed', 'RuntimeError: stale')]


def test_diagnostic_canvas_paints_and_retains_nearest_pixels(app):
    data = frame_diagnostics(inference(4, [0, 0, CTC_BLANK_INDEX, 1]))
    canvas = FrameCanvas(); canvas.set_data(data)
    pixels = canvas.grab().toImage()
    assert pixels.pixelColor(canvas.LEFT + 1, 1).getRgb()[:3] == (23, 45, 67)
    assert pixels.pixelColor(canvas.LEFT + canvas.COLUMN * 3 + 1, 1).getRgb()[:3] == (23, 45, 67)
    assert pixels.width() == canvas.LEFT + canvas.COLUMN * 4
