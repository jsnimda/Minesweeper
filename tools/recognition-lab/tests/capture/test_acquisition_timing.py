from types import SimpleNamespace

import mss
import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage

from recognition_lab.capture import screen
from recognition_lab.recognition import trace
from recognition_lab.recognition.trace import TraceRecorder, trace_context


MONITOR = dict(left=0, top=0, width=2, height=2)


@pytest.fixture
def mss_backend(monkeypatch):
    instances = []
    events = []

    class MSS:
        monitors = [MONITOR.copy(), MONITOR]
        fail = False
        construct_failure = False
        enter_failure = False
        close_failure = False
        suppress_exit = False

        def __init__(self):
            events.append(('init', self))
            if type(self).construct_failure:
                raise RuntimeError('init failed')
            self.closed = False
            instances.append(self)

        def __enter__(self):
            events.append(('enter', self))
            if type(self).enter_failure:
                raise RuntimeError('entry failed')
            return self

        def __exit__(self, *args):
            events.append(('exit', self))
            self.close()
            return type(self).suppress_exit

        def close(self):
            events.append(('close', self))
            if type(self).close_failure:
                raise RuntimeError('close failed')
            assert not self.closed
            self.closed = True

        def grab(self, rect):
            events.append(('grab', self))
            if type(self).fail:
                raise RuntimeError('grab failed')
            return np.broadcast_to([10, 20, 30, 255],
                                   (rect['height'], rect['width'], 4)).astype(np.uint8)

    monkeypatch.setattr(mss, 'MSS', MSS)
    return instances, events, MSS


def use_clock(monkeypatch):
    ticks = iter(range(0, 100_000_000, 1_000_000))
    monkeypatch.setattr(trace, 'perf_counter_ns', lambda: next(ticks))


def capture_with_parent(recorder, function):
    with recorder.span('Capture Screen', detached=True) as root:
        with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
            with trace_context(recorder, acquire):
                result = function()
    return result, root, acquire


def test_fresh_mss_records_initialization_grab_conversion_and_closure(monkeypatch, mss_backend):
    instances, events, _ = mss_backend
    use_clock(monkeypatch)
    metadata_ticks = iter((1.0, 1.25))
    monkeypatch.setattr(screen, 'perf_counter', lambda: next(metadata_ticks))
    recorder = TraceRecorder()
    frame, root, acquire = capture_with_parent(
        recorder, lambda: screen.capture_frame('MSS', MONITOR, (0, 0, 2, 2), False))

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS initialization', 'MSS grab',
        'MSS RGB conversion', 'MSS closure',
    ]
    assert [(span.start_ns // 1_000_000, span.end_ns // 1_000_000)
            for span in trace_value.spans] == [
        (0, 11), (1, 10), (2, 3), (4, 5), (6, 7), (8, 9),
    ]
    assert all(span.parent_id == acquire for span in trace_value.spans[2:])
    assert all(span.status == 'completed' for span in trace_value.spans)
    assert frame.image[0, 0].tolist() == [30, 20, 10]
    assert frame.capture.reuse_mss is False
    assert frame.metadata.capture_duration_ms == 250.0
    assert len(instances) == 1 and instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter', 'grab', 'exit', 'close']


def test_persistent_mss_records_only_actual_grab_and_conversion(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    # Construct the reusable instance outside the measured acquisition.
    persistent = MSS()
    events.clear()
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    frame, root, acquire = capture_with_parent(
        recorder, lambda: screen.capture_frame('MSS', MONITOR, None, True, mss_instance=persistent))

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS grab', 'MSS RGB conversion',
    ]
    assert [(span.start_ns // 1_000_000, span.end_ns // 1_000_000)
            for span in trace_value.spans] == [(0, 7), (1, 6), (2, 3), (4, 5)]
    assert all(span.parent_id == acquire for span in trace_value.spans[2:])
    assert not persistent.closed
    assert [event[0] for event in events] == ['grab']
    assert frame.capture.reuse_mss is True
    assert frame.image[0, 0].tolist() == [30, 20, 10]


def test_fresh_mss_failure_records_failed_grab_and_actual_closure(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    MSS.fail = True

    with pytest.raises(RuntimeError, match='grab failed'):
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS initialization', 'MSS grab', 'MSS closure',
    ]
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['Acquire screen'].status == 'failed'
    assert by_name['MSS grab'].status == 'failed'
    assert by_name['MSS grab'].error_type == 'RuntimeError'
    assert by_name['MSS closure'].status == 'completed'
    assert by_name['MSS closure'].parent_id == by_name['Acquire screen'].id
    assert [(span.start_ns // 1_000_000, span.end_ns // 1_000_000)
            for span in trace_value.spans] == [(0, 9), (1, 8), (2, 3), (4, 5), (6, 7)]
    assert instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter', 'grab', 'exit', 'close']


def test_fresh_mss_constructor_failure_records_only_failed_initialization(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    MSS.construct_failure = True

    with pytest.raises(RuntimeError, match='init failed'):
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS initialization',
    ]
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['MSS initialization'].status == 'failed'
    assert by_name['MSS initialization'].error_type == 'RuntimeError'
    assert by_name['Acquire screen'].status == 'failed'
    assert instances == []
    assert [event[0] for event in events] == ['init']


def test_fresh_mss_entry_failure_does_not_invent_cleanup(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    MSS.enter_failure = True

    with pytest.raises(RuntimeError, match='entry failed'):
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS initialization',
    ]
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['MSS initialization'].status == 'completed'
    assert by_name['Acquire screen'].status == 'failed'
    assert not instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter']


def test_fresh_mss_conversion_failure_still_closes_instance(monkeypatch, mss_backend):
    instances, events, _ = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    monkeypatch.setattr(screen, '_mss_rgb',
                        lambda shot: (_ for _ in ()).throw(RuntimeError('conversion failed')))

    with pytest.raises(RuntimeError, match='conversion failed'):
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'MSS initialization', 'MSS grab',
        'MSS RGB conversion', 'MSS closure',
    ]
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['MSS grab'].status == 'completed'
    assert by_name['MSS RGB conversion'].status == 'failed'
    assert by_name['MSS closure'].status == 'completed'
    assert instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter', 'grab', 'exit', 'close']


def test_fresh_mss_close_failure_propagates_and_marks_closure_failed(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    MSS.close_failure = True

    with pytest.raises(RuntimeError, match='close failed'):
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    trace_value = recorder.snapshot()
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['MSS closure'].status == 'failed'
    assert by_name['MSS closure'].error_type == 'RuntimeError'
    assert by_name['Acquire screen'].status == 'failed'
    assert not instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter', 'grab', 'exit', 'close']


def test_fresh_mss_body_and_cleanup_failure_preserve_exception_context(monkeypatch, mss_backend):
    instances, events, MSS = mss_backend
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    MSS.fail = True
    MSS.close_failure = True

    with pytest.raises(RuntimeError, match='close failed') as exc_info:
        with recorder.span('Capture Screen', detached=True) as root:
            with recorder.span('Acquire screen', parent_id=root, detached=True) as acquire:
                with trace_context(recorder, acquire):
                    screen.capture_frame('MSS', MONITOR, None, True)

    assert isinstance(exc_info.value.__context__, RuntimeError)
    assert str(exc_info.value.__context__) == 'grab failed'
    trace_value = recorder.snapshot()
    by_name = {span.name: span for span in trace_value.spans}
    assert by_name['MSS grab'].status == 'failed'
    assert by_name['MSS closure'].status == 'failed'
    assert not instances[0].closed
    assert [event[0] for event in events] == ['init', 'enter', 'grab', 'exit', 'close']


def test_measured_close_preserves_context_manager_suppression(monkeypatch):
    use_clock(monkeypatch)
    recorder = TraceRecorder()
    seen = []

    class Manager:
        def __enter__(self):
            seen.append('enter')
            return 'capture'

        def __exit__(self, exc_type, exc, tb):
            seen.append((exc_type, str(exc), tb is not None))
            return True

    with recorder.span('Capture Screen') as root:
        with trace_context(recorder, root):
            with screen._measured_close(Manager(), 'MSS closure') as value:
                assert value == 'capture'
                raise ValueError('suppressed')

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == ['Capture Screen', 'MSS closure']
    assert trace_value.spans[1].status == 'completed'
    assert seen == ['enter', (ValueError, 'suppressed', True)]


def test_qt_records_actual_grab_and_rgb_conversion(monkeypatch):
    raw = bytearray([10, 20, 30, 255, 40, 50, 60, 255,
                     70, 80, 90, 255, 100, 110, 120, 255])
    qimage = QImage(raw, 2, 2, 8, QImage.Format.Format_RGBA8888)
    grabs = []

    class Screen:
        def geometry(self):
            return QRect(0, 0, 2, 2)

        def grabWindow(self, *args):
            grabs.append(args)
            return SimpleNamespace(isNull=lambda: False, toImage=lambda: qimage)

        def name(self):
            return 'Test display'

        def devicePixelRatio(self):
            return 1.0

    use_clock(monkeypatch)
    recorder = TraceRecorder()
    frame, root, acquire = capture_with_parent(
        recorder, lambda: screen.capture_frame('Qt', Screen(), None, True))

    trace_value = recorder.snapshot()
    assert [span.name for span in trace_value.spans] == [
        'Capture Screen', 'Acquire screen', 'Qt screen grab', 'Qt RGB conversion',
    ]
    assert [(span.start_ns // 1_000_000, span.end_ns // 1_000_000)
            for span in trace_value.spans] == [(0, 7), (1, 6), (2, 3), (4, 5)]
    assert all(span.parent_id == acquire for span in trace_value.spans[2:])
    assert grabs == [(0, 0, 0, 2, 2)]
    assert frame.image.tolist() == [
        [[10, 20, 30], [40, 50, 60]],
        [[70, 80, 90], [100, 110, 120]],
    ]
    assert frame.capture.backend == 'Qt'
