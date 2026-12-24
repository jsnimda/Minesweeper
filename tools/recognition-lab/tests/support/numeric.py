import numpy as np
"""Numeric selections and pending worker delivery without constructing a window."""
from types import SimpleNamespace

from PIL import Image

from numeric_recognition.inference import NumericInference
from numeric_recognition.labels import CTC_BLANK_INDEX, NUM_CLASSES, encode_text

from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.results import Crop, Detection, NumericRecognition, RecognitionResult
from tests.support.recognition import recognition_controller, recognition_session


def numeric_inference(crop, input_image, text):
    """Build deterministic CTC evidence for a known literal transcription."""
    import torch

    path = []
    for token in encode_text(text):
        if path and path[-1] == token:
            path.append(CTC_BLANK_INDEX)
        path.append(token)
    assert len(path) <= input_image.width
    path.extend([CTC_BLANK_INDEX] * (input_image.width - len(path)))
    logits = torch.zeros((input_image.width, NUM_CLASSES))
    logits[torch.arange(input_image.width), path] = 4
    return NumericInference(text, crop.size, input_image.size, input_image, logits, tuple(path))


def make_window():
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 11
    pipeline.numeric, pipeline.numeric_id = object(), 22
    image = np.array(Image.new('RGB', (40, 20)))
    provenance = DetectionProvenance('cpu', 'cpu', 'detector.pt', 11, 1280, .25)
    result = RecognitionResult([Detection('timer', .8, (0, 0, 10, 10)),
                                Detection('mine_counter', .9, (10, 0, 20, 10)),
                                Detection('grid', .7, (20, 0, 30, 10))], detection_provenance=provenance)
    session = recognition_session(image, result)
    selection = session.selection
    selection.select(selection.snapshot.detection_id(0))
    pending = []
    window = SimpleNamespace(pipeline=pipeline, session=session, log_event=lambda *args: None,
                             operations=SimpleNamespace(active=False, current_job=1,
                                 start_worker=lambda fn, done, **kw: pending.append((fn, done))))
    window.recognition_controller = recognition_controller(session, pipeline, window.operations)
    return window, pending


def value(window, index):
    return numeric_value(window.session.frame.image, window.session.result, index, '007',
                         model_id=window.pipeline.numeric_id)


def numeric_value(image, result, index, text, *, model_id=4, trace=None):
    crop = Image.new('RGB', (10, 10))
    prepared = crop.resize((20, 20))
    inference = SimpleNamespace(text=text, original_size=crop.size, input_size=prepared.size,
                                input_image=prepared, frame_logits=np.ones((20, NUM_CLASSES)),
                                frame_path=(1, 2, 3))
    return NumericRecognition(inference, image, result, index, result.detections[index],
                              Crop((0, 0, 10, 10), False), crop, model_id, 'model.pt', 'hash',
                              'available', 'cpu', 1., 1, trace)
