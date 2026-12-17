from types import SimpleNamespace

import numpy as np
from PIL import Image
from PySide6.QtWidgets import QApplication

from recognition_lab.capture.frame import CaptureProvenance, Frame, FrameMetadata
from recognition_lab.recognition.results import DesktopMapping
from tests.integration.test_capture_continuation import initialized, window


def test_file_inspector_copy_and_independence(window, tmp_path):
    path = tmp_path / 'board.png'
    Image.new('RGB', (32, 20)).save(path)
    window.load_image(path)
    frame = window.session.frame
    assert frame.metadata == FrameMetadata('image file', file_path=str(path))
    inspector = window.inspector_controller.image_inspector
    window.inspector_pages.setCurrentWidget(inspector)
    assert window.inspector_selector.currentText() == 'Image Inspector'
    assert inspector.tree.topLevelItemCount() == 4
    inspector.copy_report_button.click()
    assert str(path) in QApplication.clipboard().text()
    item = inspector.tree.topLevelItem(0).child(0)
    inspector.tree.setCurrentItem(item)
    inspector.tree.actions()[0].trigger()
    assert QApplication.clipboard().text() == '32, 20'
    initialized(window)
    window.session.selection.select(None)
    window.refresh_selection()
    assert inspector.tree.topLevelItem(0).child(0).text(1) == '32, 20'
    assert window.inspector_pages.currentWidget() is inspector
    inspector.session = SimpleNamespace(frame=None)
    inspector.refresh()
    assert inspector.tree.topLevelItemCount() == 0 and not inspector.copy_report_button.isEnabled()


def test_cursor_mapping_and_cleanup(window):
    mapping = DesktopMapping(-100, 50, 16, 10, 32, 20)
    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), mapping, 'mapped')
    window.set_frame(frame)
    content = window.viewer_content
    inspection = SimpleNamespace(x=3.5, y=5.0, pixel=(3, 5), rgba=(1, 2, 3, 255))
    content.update_cursor_status(inspection)
    assert 'Image pixels: 3.500, 5.000' in window.cursor_status.text()
    assert 'Desktop logical: -98.250, 52.500' in window.cursor_status.text()
    assert 'RGB: 1, 2, 3' in window.cursor_status.text()
    window.canvas.cursor_left.emit()
    assert window.cursor_status.text() == 'Cursor: —' and not window.cursor_status.toolTip()
    content.update_cursor_status(inspection)
    window.content_mode.setCurrentText('Recognized board')
    assert 'Desktop logical' not in window.cursor_status.text()
    assert 'Desktop logical' not in window.cursor_status.toolTip()
    window.content_mode.setCurrentText('Source image')
    content.update_cursor_status(inspection)
    window.set_frame(Frame(np.zeros((20, 32, 3), dtype=np.uint8), None, 'unmapped'))
    assert window.cursor_status.text() == 'Cursor: —' and not window.cursor_status.toolTip()
    content.update_cursor_status(inspection)
    assert 'Desktop logical' not in window.cursor_status.text()
    content.update_cursor_status(SimpleNamespace(x=40., y=5., pixel=None, rgba=None))
    assert 'Desktop logical' not in window.cursor_status.text()


def test_continuation_and_refresh_capture_update_inspector(window, monkeypatch):
    from recognition_lab.app import main_window as ui
    from tests.integration.test_geometry_recapture import MAPPING
    initialized(window)
    provenance = CaptureProvenance('Qt', window.monitor.currentData(), (2, 3, 16, 10), True)
    first = Frame(np.zeros((20, 32, 3), dtype=np.uint8), MAPPING, 'first', provenance,
                  FrameMetadata('full-screen capture', capture_duration_ms=1.0))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: first)
    window.capture(False, continuation=True)
    inspector = window.inspector_controller.image_inspector
    inspector.copy_report()
    assert 'Duration (ms): 1.0' in QApplication.clipboard().text()
    second = Frame(np.zeros((20, 32, 3), dtype=np.uint8), MAPPING, 'second', first.capture,
                   FrameMetadata('full-screen capture', capture_duration_ms=2.0))
    monkeypatch.setattr(ui, 'capture_frame', lambda *args: second)
    window.recapture_selected_geometry()
    inspector.copy_report()
    assert 'Duration (ms): 2.0' in QApplication.clipboard().text()
    assert window.session.frame is second


def test_invalid_mapping_is_not_presented_as_desktop_coordinates(window):
    frame = Frame(np.zeros((20, 32, 3), dtype=np.uint8), DesktopMapping(0, 0, 16, 10, 64, 40), 'invalid')
    window.set_frame(frame)
    window.viewer_content.update_cursor_status(SimpleNamespace(x=3., y=5., pixel=(3, 5), rgba=(0, 0, 0, 255)))
    assert 'Desktop logical' not in window.cursor_status.text()
    window.inspector_controller.image_inspector.copy_report()
    assert 'Availability: Unavailable' in QApplication.clipboard().text()


def test_folder_navigation_updates_file_metadata(window, tmp_path):
    paths = [tmp_path / 'one.png', tmp_path / 'two.png']
    for path in paths:
        Image.new('RGB', (3, 4)).save(path)
    window.folder_files = paths
    window.folder_selected(0)
    assert window.session.frame.metadata.file_path == str(paths[0])
    window.folder_selected(1)
    assert window.session.frame.metadata.file_path == str(paths[1])
    window.inspector_controller.image_inspector.copy_report()
    assert str(paths[1]) in QApplication.clipboard().text()
    assert str(paths[0]) not in QApplication.clipboard().text()
