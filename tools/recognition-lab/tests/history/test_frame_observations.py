import numpy as np
import pytest

from recognition_lab.capture.frame import Frame
from recognition_lab.history.recording import HistoryRecorder


def test_actual_frame_observations_reuse_and_independence():
    recorder = HistoryRecorder()
    first = Frame(np.zeros((2, 3, 3), dtype=np.uint8), None, 'first')
    context = recorder.record_file(first, 'board.png')
    initial = recorder.image_for_frame(first)
    assert initial == recorder.repository.store.initial_artifacts(context.id)[0]
    assert recorder.image_for_frame(first) == initial
    first.image[0, 0] = 7
    changed = recorder.image_for_frame(first)
    assert changed.id != initial.id
    assert recorder.repository.payload(initial.id)[0, 0, 0] == 0
    second = Frame(first.image.copy(), None, 'continued')
    continued = recorder.image_for_frame(second)
    assert continued.id != changed.id and continued.producer_id is None
    assert recorder.current_context == context
    recorder.repository.clear()
    assert recorder.image_for_frame(second) is None


def test_failed_frame_encoding_does_not_change_current_artifact(monkeypatch):
    recorder = HistoryRecorder()
    frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), None, 'frame')
    context = recorder.record_file(frame, 'board.png')
    initial = recorder.image_for_frame(frame)
    other = Frame(frame.image.copy(), None, 'other')
    monkeypatch.setattr(recorder.repository.images, 'encode', lambda image: (_ for _ in ()).throw(ValueError('failed')))
    with pytest.raises(ValueError):
        recorder.image_for_frame(other)
    assert recorder.current_context == context
    assert recorder.image_for_frame(frame) == initial
