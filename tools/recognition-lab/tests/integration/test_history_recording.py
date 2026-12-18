import numpy as np
import pytest
from PIL import Image

from recognition_lab.app import main_window as ui
from recognition_lab.capture.frame import Frame, FrameMetadata
from recognition_lab.history import HistoryRepository
from recognition_lab.recognition.results import DesktopMapping
from tests.integration.test_capture_continuation import window
from tests.integration.test_geometry_recapture import captured_region, initialized


def test_files_folder_and_recording_failure(window, tmp_path, monkeypatch):
    path = tmp_path / 'board.png'
    Image.new('RGB', (8, 6), (3, 4, 5)).save(path)
    recorder = window.history_recorder
    assert isinstance(recorder.repository, HistoryRepository)
    window.load_image(path)
    first = recorder.current_context
    assert first.source_description == 'board.png'
    refs = recorder.repository.store.initial_artifacts(first.id)
    pixels = recorder.repository.payload(refs[0].id)
    metadata = recorder.repository.payload(refs[1].id)
    assert metadata['dimensions'] == (8, 6)
    assert metadata['frame_metadata']['file_path'] == str(path)
    window.session.frame.image[:] = 0
    assert tuple(pixels[0, 0]) == (3, 4, 5)
    window.folder_files = [path]
    window.folder_selected(0)
    second = recorder.current_context
    assert second.id != first.id
    window.folder_selected(-1)
    assert recorder.current_context == second
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    window.load_image(tmp_path / 'missing.png')
    assert recorder.current_context == second
    monkeypatch.setattr(recorder.repository.images, 'encode', lambda image: (_ for _ in ()).throw(ValueError('encode failed')))
    window.load_image(path)
    assert recorder.current_context is None
    assert len(recorder.repository.store.children(recorder.repository.session.id)) == 2
    assert tuple(window.session.frame.image[0, 0]) == (3, 4, 5)


@pytest.mark.parametrize('region', [False, True])
def test_independent_capture_and_cancel(window, monkeypatch, region):
    frame = Frame(np.zeros((3, 4, 3), dtype=np.uint8), DesktopMapping(1, 2, 4, 3, 4, 3),
                  'capture', metadata=FrameMetadata('capture', capture_duration_ms=12, monitor_name='display'))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    if region:
        monkeypatch.setattr(ui, 'select_region', lambda *args: (0, 0, 4, 3))
    window.capture(region)
    recorder = window.history_recorder
    context = recorder.current_context
    assert context.source_description == ('Region capture' if region else 'Screen capture')
    refs = recorder.repository.store.initial_artifacts(context.id)
    metadata = recorder.repository.payload(refs[1].id)
    assert metadata['capture']['backend'] == 'Qt'
    assert metadata['desktop_mapping']['origin_x'] == 1
    assert metadata['frame_metadata']['capture_duration_ms'] == 12
    monkeypatch.setattr(ui, 'select_region', lambda *args: None)
    window.capture(True)
    assert recorder.current_context == context


def test_internal_recapture_and_clear(window, monkeypatch):
    captured_region(window, monkeypatch)
    recorder = window.history_recorder
    context = recorder.current_context
    initialized(window)
    window.recapture_selected_geometry()
    assert recorder.current_context == context
    window.content_mode.setCurrentText('Source image')
    assert recorder.current_context == context
    recorder.repository.clear()
    assert recorder.current_context is None


@pytest.mark.parametrize('region', [False, True])
def test_continuation_capture_keeps_context_and_initial_artifacts(window, tmp_path, monkeypatch, region):
    path = tmp_path / 'board.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    initialized(window)
    recorder = window.history_recorder
    store = recorder.repository.store
    context = recorder.current_context
    contexts = store.children(recorder.repository.session.id)
    artifacts = store.initial_artifacts(context.id)
    frame = Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'continued')
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: frame)
    monkeypatch.setattr(ui, 'select_region', lambda *args: (0, 0, 32, 20))
    window.capture(region, continuation=True)
    assert window.session.frame is frame
    assert recorder.current_context == context
    assert store.children(recorder.repository.session.id) == contexts
    assert store.initial_artifacts(context.id) == artifacts


def test_continuation_cancellation_failure_and_deleted_context(window, tmp_path, monkeypatch):
    path = tmp_path / 'board.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    initialized(window)
    recorder = window.history_recorder
    store = recorder.repository.store
    context = recorder.current_context
    original = store.children(recorder.repository.session.id)
    monkeypatch.setattr(ui.QMessageBox, 'warning', lambda *args: None)
    monkeypatch.setattr(ui, 'select_region', lambda *args: None)
    window.capture(True, continuation=True)
    assert recorder.current_context == context
    def fail(*args):
        raise ValueError('capture failed')
    monkeypatch.setattr(ui, 'capture_frame', fail)
    window.capture(False, continuation=True)
    assert recorder.current_context == context
    assert store.children(recorder.repository.session.id) == original
    recorder.repository.clear()
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: Frame(np.ones((20, 32, 3), dtype=np.uint8), None, 'continued'))
    window.capture(False, continuation=True)
    assert recorder.current_context is None
    assert store.children(recorder.repository.session.id) == ()
