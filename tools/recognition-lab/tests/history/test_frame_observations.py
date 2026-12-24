from weakref import ref

import numpy as np
import pytest

from recognition_lab.capture.frame import CaptureProvenance, Frame, FrameMetadata
from recognition_lab.history.recording import HistoryRecorder
from recognition_lab.recognition.results import DesktopMapping


def unexpected(*args):
    pytest.fail('Retained source reuse must not encode, decode, or compare pixels')


def test_actual_frame_observations_reuse_and_independence(monkeypatch):
    recorder = HistoryRecorder()
    repo = recorder.repository
    monkeypatch.setattr(repo.images, 'encode', unexpected)
    monkeypatch.setattr(repo.images, 'decode', unexpected)
    monkeypatch.setattr(np, 'array_equal', unexpected)
    pixels = np.zeros((2, 3, 3), dtype=np.uint8)
    first = Frame(pixels, None, 'first')
    context = recorder.record_file(first, 'board.png')
    initial = recorder.image_for_frame(first)
    assert initial == repo.store.initial_artifacts(context.id)[0]
    assert repo.source(initial.id) is first
    assert repo.payload(initial.id) is first.image is pixels
    with pytest.raises(ValueError):
        repo.payload(initial.id)[0, 0] = 7
    second = Frame(first.image.copy(), None, 'continued')
    continued = recorder.image_for_frame(second)
    assert continued.id != initial.id and continued.producer_id is None
    assert repo.source(continued.id) is second
    assert not np.shares_memory(second.image, first.image)
    assert recorder.image_for_frame(first) == initial
    assert recorder.image_for_frame(second) == continued
    assert recorder.current_context == context


def test_clear_releases_historical_source_and_rebinds_live_source():
    recorder = HistoryRecorder()
    mapping = DesktopMapping(1.5, 2.5, 6, 4, 3, 2)
    metadata = FrameMetadata('image file', file_path='board.png')
    live = Frame(np.zeros((2, 3, 3), dtype=np.uint8), mapping, 'live', metadata=metadata)
    old = recorder.record_file(live, 'board.png')
    historic = Frame(live.image.copy(), None, 'old observation')
    observation = recorder.image_for_frame(historic)
    historic_ref = ref(historic)
    del historic
    assert historic_ref() is not None

    recorder.clear()

    assert historic_ref() is None
    with pytest.raises(KeyError):
        recorder.repository.source(observation.id)
    new = recorder.context_for_workflow(live)
    assert new.id != old.id and new.source_description == old.source_description
    source = recorder.repository.source(recorder.image_for_frame(live).id)
    assert source is live and source.image is live.image
    assert source.mapping is mapping and source.metadata is metadata


def test_failed_observation_recording_does_not_change_current_artifact(monkeypatch):
    recorder = HistoryRecorder()
    frame = Frame(np.zeros((2, 2, 3), dtype=np.uint8), None, 'frame')
    context = recorder.record_file(frame, 'board.png')
    initial = recorder.image_for_frame(frame)
    other = Frame(frame.image.copy(), None, 'other')

    def fail(*args):
        raise ValueError('failed')

    monkeypatch.setattr(recorder.repository, 'record_source_observation', fail)
    with pytest.raises(ValueError):
        recorder.image_for_frame(other)
    assert recorder.current_context == context
    assert recorder.image_for_frame(frame) == initial

def test_clear_uses_the_continuation_source_description():
    recorder = HistoryRecorder()
    recorder.record_file(Frame(np.zeros((2, 3, 3), dtype=np.uint8), None, 'file'), 'board.png')
    capture = CaptureProvenance('MSS', (0, 0, 100, 100), (5, 7, 3, 2), False)
    continued = Frame(np.zeros((2, 3, 3), dtype=np.uint8), None, 'continued', capture)
    recorder.image_for_frame(continued)
    recorder.clear()

    context = recorder.context_for_workflow(continued)

    assert context.source_description == 'Region capture' and context.source_type == 'region capture'
    artifact, _ = recorder.repository.store.initial_artifacts(context.id)
    assert recorder.repository.source(artifact.id) is continued
