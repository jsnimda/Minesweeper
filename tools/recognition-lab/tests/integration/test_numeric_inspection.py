import numpy as np
from dataclasses import replace
from types import SimpleNamespace

import pytest
from PIL import Image
from PySide6.QtWidgets import QApplication, QTabWidget

from recognition_lab.inspection.numeric_inspection import NumericPreviews, numeric_section, rgb_qimage
from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.viewer.rendering import current_numeric_labels
from tests.support.recognition import recognition_session
from tests.integration.test_capture_continuation import window
from recognition_lab.recognition.results import Crop, Detection, NumericRecognition, RecognitionResult
from recognition_lab.inspection.inspector_controller import InspectorController, inspection_content, selected_numeric_result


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


def test_previews_use_stored_rgb_pixels_and_clear(module_app):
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


def test_selection_and_invalidation_preserve_other_inspector_sections(module_app):
    detections = [Detection('timer', .8, (0, 0, 2, 1)), Detection('mine_counter', .7, (2, 0, 4, 1)),
                  Detection('reset_button', .6, (4, 0, 6, 1))]
    provenance = DetectionProvenance('cpu', 'cpu', 'detector.pt', 11, 1280, .25)
    source = RecognitionResult(detections, detection_provenance=provenance)
    image = np.array(Image.new('RGB', (6, 1)))
    session = recognition_session(image, source)
    state = session.selection
    crop = Image.new('RGB', (2, 1), (255, 0, 0))
    first = result_for(crop, source, 0, '001', crop)
    second = result_for(Image.new('RGB', (2, 1), (0, 0, 255)), source, 1, '', crop)
    state.numeric_results.update({0: replace(first, source_image=image), 1: replace(second, source_image=image)})
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 11
    pipeline.numeric, pipeline.numeric_id = object(), 42
    assert current_numeric_labels(state, image, pipeline) == ((0, '001'), (1, ''))
    panel = NumericPreviews()
    for index, text, color in [(0, '001', (255, 0, 0)), (1, '(empty prediction)', (0, 0, 255))]:
        state.select(state.snapshot.detection_id(index))
        selected = selected_numeric_result(session, pipeline)
        panel.set_result(selected)
        assert text in panel.text.text()
        assert panel.crop_preview.image.pixelColor(0, 0).getRgb()[:3] == color
        assert inspection_content(session, pipeline)[0][0].title == 'Detection'
    state.select(state.snapshot.detection_id(2))
    panel.set_result(selected_numeric_result(session, pipeline))
    assert panel.crop_preview.image.isNull()
    assert inspection_content(session, pipeline)[0][0].title == 'Detection'
    state.select(state.snapshot.detection_id(0)); state.clear_numeric()
    panel.set_result(selected_numeric_result(session, pipeline))
    assert panel.crop_preview.image.isNull() and panel.input_preview.image.isNull()
    state.replace(None)
    assert inspection_content(session, pipeline)[0] == ()


def test_qimage_owns_rgb_data():
    image = Image.new('RGB', (1, 1), (8, 16, 32))
    converted = rgb_qimage(image)
    del image
    assert converted.pixelColor(0, 0).getRgb()[:3] == (8, 16, 32)


def test_enlarged_preview_uses_nearest_neighbor(module_app):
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


@pytest.mark.parametrize('change', ['frame', 'detection', 'provenance', 'missing', 'numeric_id', 'yolo_id', 'unload'])
def test_inspector_checks_numeric_freshness_after_geometry_updates(change, module_app):
    import torch
    from numeric_recognition.labels import NUM_CLASSES
    from tests.support.numeric import make_window, value

    window, _ = make_window()
    session, pipeline = window.session, window.pipeline
    session.result.publish_detection(session.frame)
    result = value(window, 0)
    result = replace(result, crop_image=Image.fromarray(session.frame.image).crop(result.crop.box))
    result.inference.input_image = result.crop_image
    result.inference.input_size = result.crop_image.size
    result.inference.frame_logits = torch.zeros(10, NUM_CLASSES)
    result.inference.frame_path = (0,) * 10
    session.selection.numeric_results[0] = result
    window.recognition_controller.accept_result(replace(session.result).reuse_detection(session.result.detection_result),
                                                geometry_update=True)
    assert selected_numeric_result(session, pipeline) is result
    assert current_numeric_labels(session.selection, session.frame.image, pipeline) == ((0, '007'),)
    tabs = QTabWidget()
    inspector = InspectorController(lambda mode, widget: tabs.addTab(widget, mode), session, pipeline)
    inspector.refresh_properties()
    assert inspector.numeric_diagnostics.canvas.data.text == '007'
    assert not inspector.numeric_previews.crop_preview.image.isNull()
    if change == 'missing':
        result = replace(result, source_result=replace(session.result, detection_provenance=None))
    elif change == 'frame':
        result = replace(result, source_image=object())
    elif change == 'detection':
        result = replace(result, detection=replace(result.detection))
    elif change == 'provenance':
        result = replace(result, source_result=replace(
            session.result, detection_provenance=replace(session.result.detection_provenance)))
    elif change == 'numeric_id':
        pipeline.numeric_id += 1
    elif change == 'yolo_id':
        pipeline.yolo_id += 1
    else:
        pipeline.numeric = None
    session.selection.numeric_results[0] = result
    sections, numeric = inspection_content(session, pipeline)
    assert current_numeric_labels(session.selection, session.frame.image, pipeline) == ()
    inspector.refresh_properties()
    assert inspector.numeric_diagnostics.canvas.data is None
    assert inspector.numeric_previews.crop_preview.image.isNull()
    assert inspector.numeric_previews.input_preview.image.isNull()
    tabs.close()
    assert numeric is None and sections[0].title == 'Detection'
    assert sections[-1].properties[0].value == ('No numeric model loaded' if change == 'unload' else 'Not yet recognized')


def test_inspector_controller_properties_copy_and_empty_state(module_app, monkeypatch):
    from PySide6.QtCore import Qt
    from recognition_lab.inspection.inspector import property_report

    tabs = QTabWidget()
    session = recognition_session(np.zeros((20, 32, 3), dtype=np.uint8), RecognitionResult([Detection('grid', .875, (1, 2, 4, 5))]))
    pipeline = Pipeline()
    inspector = InspectorController(lambda mode, widget: tabs.addTab(widget, mode), session, pipeline)
    inspector.refresh()
    assert inspector.inspect.isHidden() and not inspector.copy_report_button.isEnabled()
    session.selection.select(session.selection.snapshot.detection_id(0))
    inspector.refresh()
    sections, _ = inspection_content(session, pipeline)
    heading = inspector.inspect.topLevelItem(0)
    assert heading.text(0) == sections[0].title and heading.isExpanded()
    item = heading.child(0)
    prop = sections[0].properties[0]
    assert item.toolTip(0) == prop.name and item.toolTip(1) == prop.value
    assert item.data(1, Qt.ItemDataRole.UserRole) == prop.value
    copied = []
    monkeypatch.setattr(QApplication, 'clipboard', lambda: SimpleNamespace(setText=copied.append))
    inspector.inspect.setCurrentItem(item)
    inspector.inspect.actions()[0].trigger()
    inspector.copy_report_button.click()
    assert copied == [prop.value, property_report(sections)]
    session.selection.replace(None)
    inspector.refresh()
    assert not inspector.inspect.topLevelItemCount() and not inspector.copy_report_button.isEnabled()
    tabs.close()


@pytest.mark.parametrize('name', ['timer', 'mine_counter'])
def test_contextual_numeric_tabs_follow_selection_and_freshness(window, name):
    import torch
    from numeric_recognition.labels import NUM_CLASSES
    from recognition_lab.recognition.state import ResultId

    pipeline = window.pipeline
    pipeline.numeric, pipeline.numeric_id = object(), 42
    source = RecognitionResult(
        [Detection(name, .9, (1, 2, 3, 3)), Detection('reset_button', .8, (4, 2, 6, 3))],
        detection_provenance=DetectionProvenance('cpu', 'cpu', 'detector.pt', pipeline.yolo_id, 1280, .25))
    window.recognition_controller.accept_result(source)
    state = window.session.selection
    tabs = window.inspector_pages
    inspector = window.inspector_controller

    def visible():
        return [tabs.tabText(i) for i in range(tabs.count()) if tabs.isTabVisible(i)]

    group = window.result_tree.topLevelItem(0)
    window.result_tree.setCurrentItem(group)
    assert visible() == ['Properties', 'Image']
    assert inspector.inspect.topLevelItem(0).text(0) == 'Unassociated detections'

    detection = state.snapshot.detection_id(0)
    state.select(detection)
    window.result_tree_controller.sync_selection()
    window.refresh_selection()
    properties = inspector.inspect.parentWidget()
    assert tabs.currentWidget() is properties
    tabs.setCurrentWidget(inspector.image_inspector)
    window.inspection_tabs.setCurrentWidget(window.layers_panel)

    crop = Image.new('RGB', (2, 1))
    result = replace(result_for(crop, source, 0, '007', crop), source_image=window.session.frame.image)
    result.inference.frame_logits = torch.zeros(2, NUM_CLASSES)
    result.inference.frame_path = (0, 0)
    state.numeric_results[0] = result
    window.refresh_selection()
    assert visible() == ['Properties', 'Numeric CTC', 'Image']
    assert tabs.currentWidget() is inspector.image_inspector

    window.recognition_controller.accept_result(replace(source).reuse_detection(source.detection_result), geometry_update=True)
    assert tabs.currentWidget() is inspector.image_inspector
    detection = state.snapshot.detection_id(0)
    window.result_tree.setCurrentItem(window.result_tree.currentItem().child(0))
    assert state.selected == ResultId(detection.snapshot, 'numeric', 0)
    assert tabs.currentWidget() is inspector.numeric_diagnostics
    assert inspector.numeric_diagnostics.canvas.data.text == '007'
    assert window.inspection_tabs.currentWidget() is window.layers_panel

    pipeline.numeric_id += 1
    window.refresh_selection()
    assert visible() == ['Properties', 'Image']
    assert tabs.currentWidget() is properties

    state.clear_numeric()
    window.refresh_selection()
    assert state.selected is None
    assert visible() == ['Image']
    assert tabs.currentWidget() is inspector.image_inspector
    assert window.inspection_tabs.currentWidget() is window.layers_panel
