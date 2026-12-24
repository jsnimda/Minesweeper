from contextlib import nullcontext
from types import SimpleNamespace
from weakref import ref

import numpy as np
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QImage

from recognition_lab.capture import screen
from recognition_lab.capture.frame import CaptureProvenance, Frame, FrameMetadata
from recognition_lab.inspection.image_inspector import image_sections


def properties(frame):
    return {section.title: {p.name: p.value for p in section.properties} for section in image_sections(frame)}


@pytest.mark.parametrize('scale,highres', [(2, True), (1, False)])
@pytest.mark.parametrize('region', [None, (5, 7, 20, 10)])
def test_qt_capture_snapshots_display_and_actual_scale(monkeypatch, scale, highres, region):
    geo = QRect(-100, 50, 80, 40)
    w, h = (region[2:] if region else (80, 40))
    image = QImage(w * scale, h * scale, QImage.Format.Format_RGBA8888)
    image.fill(0)
    class Screen:
        def geometry(self): return geo
        def grabWindow(self, *args): return SimpleNamespace(isNull=lambda: False, toImage=lambda: image)
        def name(self): return 'Retina display'
        def devicePixelRatio(self): return 2.0
    monitor = Screen()
    frame = screen.capture_frame('Qt', monitor, region, highres)
    assert frame.capture == CaptureProvenance('Qt', screen.screen_token(monitor), region, highres)
    assert frame.metadata.source_type == ('region capture' if region else 'full-screen capture')
    assert frame.metadata.monitor_bounds == (-100, 50, 80, 40)
    assert frame.metadata.display_dpr == 2.0 and frame.metadata.capture_duration_ms >= 0
    assert frame.mapping.origin_x == -100 + (region[0] if region else 0)
    assert frame.mapping.origin_y == 50 + (region[1] if region else 0)
    geo.moveTo(999, 999)
    assert frame.metadata.monitor_bounds == (-100, 50, 80, 40)
    props = properties(frame)
    assert props['Display']['Display DPR'] == '2.0'
    assert float(props['Desktop mapping']['Capture scale X (image pixels / logical unit)']) == scale
    assert float(props['Desktop mapping']['Capture scale Y (image pixels / logical unit)']) == scale


def test_mss_ambiguous_mapping_keeps_backend_bounds_without_guessing(monkeypatch):
    import mss
    monitor = dict(left=-10, top=20, width=40, height=30)
    fake_screen = SimpleNamespace(geometry=lambda: QRect(-10, 20, 40, 30),
                                  name=lambda: 'display', devicePixelRatio=lambda: 2.0)
    monkeypatch.setattr(screen.QGuiApplication, 'screens', lambda: [fake_screen, fake_screen])
    monkeypatch.setattr(mss, 'MSS', lambda: nullcontext(SimpleNamespace(grab=lambda rect: np.zeros((10, 20, 4), dtype=np.uint8))))
    frame = screen.capture_frame('MSS', monitor, (5, 6, 20, 10), False)
    monitor['left'] = 999
    assert frame.mapping is None and frame.metadata.monitor_name is None and frame.metadata.display_dpr is None
    assert frame.capture.monitor == (-10, 20, 40, 30) and frame.metadata.monitor_bounds == (-10, 20, 40, 30)
    props = properties(frame)
    assert props['Desktop mapping']['Availability'] == 'Unavailable'
    assert props['Desktop mapping']['Capture scale X (image pixels / logical unit)'] == 'Unavailable'
    assert props['Display']['Backend-reported monitor origin'] == '-10, 20'


def test_frame_construction_remains_compatible():
    frame = Frame(np.zeros((2, 3, 3), dtype=np.uint8), None, 'old')
    assert frame.capture is None and frame.metadata is None
    assert FrameMetadata('image file', file_path='a.png').file_path == 'a.png'

def test_qt_recapture_token_resolves_only_the_original_live_screen(monkeypatch):
    class Screen:
        pass

    screens = [Screen()]
    original = ref(screens[0])
    monkeypatch.setattr(screen.QGuiApplication, 'screens', lambda: list(screens))
    provenance = screen.capture_provenance('Qt', screens[0], None, True)
    assert screen.capture_monitor(provenance) is screens[0]
    screens[:] = [Screen()]
    assert original() is None
    with pytest.raises(ValueError, match='Capture monitor is unavailable'):
        screen.capture_monitor(provenance)
