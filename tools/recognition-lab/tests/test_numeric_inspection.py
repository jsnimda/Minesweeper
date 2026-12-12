from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication

from recognition_lab.inspection.numeric_inspection import NumericPreviews, numeric_section, rgb_qimage
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Crop, Detection, NumericRecognition, RecognitionResult
from recognition_lab.app.main_window import MainWindow


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def result_for(image, source, index, text, input_image):
    inference = SimpleNamespace(text=text, original_size=image.size, input_size=input_image.size, input_image=input_image)
    return NumericRecognition(inference, object(), source, index, source.detections[index],
                              Crop((1, 2, 3, 3), True), image, 42, '/a/long/checkpoint.pt',
                              'abc123', 'available', 'cpu', 12.3456, 7)


def test_metadata_and_literal_output():
    source = RecognitionResult([Detection('mine_counter', .875, (1.2, 2.0, 2.8, 3.0))])
    crop = Image.new('RGB', (2, 1))
    result = result_for(crop, source, 0, '-00:1', Image.new('RGB', (16, 8)))
    values = {p.name: p.value for p in numeric_section(result).properties}
    assert values == {'Recognized text': '-00:1', 'Detection class': 'mine_counter',
                      'Detection confidence': '0.875', 'Detection box (screenshot px)': '(1.2, 2.0, 2.8, 3.0)',
                      'Crop box (screenshot px)': '(1, 2, 3, 3)', 'Crop clipped to screenshot': 'Yes',
                      'Original crop size (px)': '2 × 1', 'Model input size (px)': '16 × 8',
                      'Preprocessing resolution': 'Increased', 'Numeric checkpoint': '/a/long/checkpoint.pt',
                      'Numeric model load ID': '42', 'Checkpoint SHA-256': 'abc123', 'Checkpoint epoch': '7',
                      'Execution device': 'cpu', 'Recognition duration (ms)': '12.346', 'Status': 'Recognized'}
    result.inference.text = ''
    assert numeric_section(result).properties[0].value == '(empty prediction)'
    result.inference.input_size = (2, 1)
    assert dict((p.name, p.value) for p in numeric_section(result).properties)['Preprocessing resolution'] == 'Preserved'
    result.inference.input_size = (1, 1)
    result.inference.original_size = (2, 2)
    assert dict((p.name, p.value) for p in numeric_section(result).properties)['Preprocessing resolution'] == 'Decreased'


def test_previews_use_stored_rgb_pixels_and_clear(app):
    crop = Image.new('RGB', (2, 1)); crop.putdata([(255, 0, 0), (0, 0, 255)])
    prepared = Image.new('RGB', (4, 2), (0, 255, 0)); prepared.putpixel((0, 0), (1, 2, 3))
    source = RecognitionResult([Detection('timer', .9, (1, 2, 3, 3))])
    result = result_for(crop, source, 0, '00:01', prepared)
    panel = NumericPreviews(); panel.set_result(result)
    assert panel.crop_title.text() == 'Original crop · 2 × 1 px'
    assert panel.input_title.text() == 'Model input · 4 × 2 px'
    assert panel.crop_preview.image.size().toTuple() == (2, 1)
    assert panel.input_preview.image.size().toTuple() == (4, 2)
    assert panel.crop_preview.image.pixelColor(0, 0).getRgb()[:3] == (255, 0, 0)
    assert panel.crop_preview.image.pixelColor(1, 0).getRgb()[:3] == (0, 0, 255)
    assert panel.input_preview.image.pixelColor(0, 0).getRgb()[:3] == (1, 2, 3)
    crop.putpixel((0, 0), (0, 0, 0)); prepared.putpixel((0, 0), (0, 0, 0))
    assert panel.crop_preview.image.pixelColor(0, 0).red() == 255
    assert panel.input_preview.image.pixelColor(0, 0).getRgb()[:3] == (1, 2, 3)
    panel.set_result(None)
    assert panel.crop_preview.image.isNull() and panel.input_preview.image.isNull()
    assert panel.text.text() == ''


def test_selection_and_invalidation_preserve_other_inspector_sections(app):
    detections = [Detection('timer', .8, (0, 0, 2, 1)), Detection('mine_counter', .7, (2, 0, 4, 1)),
                  Detection('reset_button', .6, (4, 0, 6, 1))]
    source = RecognitionResult(detections)
    state = RecognitionSelection(); state.replace(source)
    crop = Image.new('RGB', (2, 1), (255, 0, 0))
    first = result_for(crop, source, 0, '001', crop)
    second = result_for(Image.new('RGB', (2, 1), (0, 0, 255)), source, 1, '', crop)
    state.numeric_results.update({0: first, 1: second})
    window = SimpleNamespace(recognition=state)
    panel = NumericPreviews()
    for index, text, color in [(0, '001', (255, 0, 0)), (1, '(empty prediction)', (0, 0, 255))]:
        state.select(state.snapshot.detection_id(index))
        selected = MainWindow.selected_numeric_result(window)
        panel.set_result(selected)
        assert text in panel.text.text()
        assert panel.crop_preview.image.pixelColor(0, 0).getRgb()[:3] == color
        assert MainWindow.selected_inspector_sections(window)[0].title == 'Detection'
    state.select(state.snapshot.detection_id(2))
    panel.set_result(MainWindow.selected_numeric_result(window))
    assert panel.crop_preview.image.isNull()
    assert MainWindow.selected_inspector_sections(window)[0].title == 'Detection'
    state.select(state.snapshot.detection_id(0)); state.clear_numeric()
    panel.set_result(MainWindow.selected_numeric_result(window))
    assert panel.crop_preview.image.isNull() and panel.input_preview.image.isNull()
    state.replace(None)
    assert MainWindow.selected_inspector_sections(window) == ()


def test_qimage_owns_rgb_data():
    image = Image.new('RGB', (1, 1), (8, 16, 32))
    converted = rgb_qimage(image)
    del image
    assert converted.pixelColor(0, 0).getRgb()[:3] == (8, 16, 32)


def test_enlarged_preview_uses_nearest_neighbor(app):
    image = Image.new('RGB', (2, 1))
    image.putdata([(255, 0, 0), (0, 0, 255)])
    source = RecognitionResult([Detection('timer', .9, (0, 0, 2, 1))])
    panel = NumericPreviews()
    panel.set_result(result_for(image, source, 0, '1', image.copy()))
    preview = panel.crop_preview
    preview.resize(144, 72)
    pixels = preview.grab().toImage()
    assert pixels.pixelColor(71, 36).getRgb()[:3] == (255, 0, 0)
    assert pixels.pixelColor(72, 36).getRgb()[:3] == (0, 0, 255)
    assert panel.input_preview.image.pixelColor(0, 0).getRgb()[:3] == (255, 0, 0)
