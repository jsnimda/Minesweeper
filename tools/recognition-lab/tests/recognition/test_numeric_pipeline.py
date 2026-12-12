from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from recognition_lab.recognition.pipeline import Pipeline
from recognition_lab.recognition.results import Detection, RecognitionResult


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(()))

    def forward(self, images, widths):
        logits = torch.zeros((1, images.shape[-1], 13))
        logits[:, :, 12] = 1
        return logits


def test_numeric_crop_and_rejections():
    pipeline = Pipeline()
    pipeline.yolo, pipeline.yolo_id = object(), 1
    pipeline.numeric = SimpleNamespace(model=Model(), metadata={'epoch': 3})
    pipeline.numeric_id, pipeline.numeric_path = 2, 'checkpoint.pt'
    pipeline.numeric_identity = SimpleNamespace(sha256='hash', fingerprint_status='available')
    result = RecognitionResult([Detection('timer', .8, (-.2, 1.1, 4.1, 9.))],
                               detection_provenance=SimpleNamespace(model_id=1))
    output = pipeline.recognize_numeric(Image.new('RGB', (10, 10)), result, 0)
    assert output.checkpoint_epoch == 3
    assert output.crop.box == (0, 1, 5, 9)
    assert output.crop.clipped and output.inference.text == ''
    forward = [s for s in output.execution_trace.spans if s.passes == 1]
    assert len(forward) == 1 and forward[0].inputs == 1 and forward[0].device == 'cpu'
    assert any(s.name == 'CTC decoding' for s in output.execution_trace.spans)
    for detection in (Detection('grid', .5, (0, 0, 2, 2)),
                      Detection('timer', .5, (float('nan'), 0, 2, 2)),
                      Detection('timer', .5, (20, 0, 21, 2))):
        result.detections[0] = detection
        with pytest.raises(ValueError):
            pipeline.recognize_numeric(Image.new('RGB', (10, 10)), result, 0)
