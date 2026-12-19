import numpy as np
import pytest

from recognition_lab.capture.frame import Frame
from recognition_lab.execution import Lifecycle
from recognition_lab.history.recording import HistoryRecorder
from recognition_lab.recognition.trace import TraceRecorder


@pytest.mark.parametrize('failure_stage', ['start', 'complete', 'cleanup'])
def test_open_image_execution_recording_failure(monkeypatch, failure_stage):
    recorder = HistoryRecorder()
    frame = Frame(np.zeros((6, 8, 3), dtype=np.uint8), None, 'Test image')
    trace = TraceRecorder()
    with trace.span('Open Image'):
        for name in ('Load image file', 'Prepare image', 'Publish image'):
            with trace.span(name):
                pass
    store = recorder.repository.store
    original_transition = store.transition
    original_error = ValueError('acquisition transition failed')

    def transition(identity, status, *, outcome=None):
        name = store.get(identity).name
        if failure_stage == 'start' and name == 'Open Image' and status == Lifecycle.RUNNING:
            raise original_error
        if failure_stage != 'start' and name == 'Prepare image' and status == Lifecycle.COMPLETED:
            raise original_error
        if failure_stage == 'cleanup' and status == Lifecycle.CANCELLED:
            raise RuntimeError('cleanup write failed')
        return original_transition(identity, status, outcome=outcome)

    monkeypatch.setattr(store, 'transition', transition)
    with pytest.raises(ValueError) as caught:
        recorder.record_file(frame, 'board.png', trace=trace.snapshot())

    assert caught.value is original_error
    context, = store.children(recorder.repository.session.id)
    execution, = store.children(context.id)
    if failure_stage == 'cleanup':
        assert original_error.__notes__ == ['Acquisition execution cleanup failed: cleanup write failed']
    elif failure_stage == 'start':
        assert execution.status == Lifecycle.CANCELLED
        assert store.children(execution.id) == ()
    else:
        assert execution.status == Lifecycle.FAILED
        assert execution.outcome.code == 'recording_failed'
        assert [op.status for op in store.children(execution.id)] == [
            Lifecycle.CANCELLED, Lifecycle.CANCELLED, Lifecycle.CANCELLED, Lifecycle.COMPLETED]
