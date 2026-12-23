import numpy as np
"""Numeric selections and pending worker delivery without constructing a window."""
from types import SimpleNamespace

from PIL import Image

from numeric_recognition.inference import NumericInference
from numeric_recognition.labels import CTC_BLANK_INDEX, NUM_CLASSES, encode_text

from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.provenance import DetectionProvenance
from recognition_lab.recognition.results import Detection, RecognitionResult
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
    return SimpleNamespace(source_image=window.session.frame.image, source_result=window.session.result,
                           detection_index=index, detection=window.session.result.detections[index],
                           model_id=window.pipeline.numeric_id,
                           inference=SimpleNamespace(text='007', original_size=(10, 10), input_size=(10, 10)),
                           crop=SimpleNamespace(box=(0, 0, 10, 10), clipped=False),
                           checkpoint_path='model.pt', checkpoint_sha256='hash', fingerprint_status='available',
                           checkpoint_epoch=1, execution_device='cpu', duration_ms=1.)
