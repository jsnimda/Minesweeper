"""Capture on the Qt thread; mappings are explicit and monitor-specific."""
import sys
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from itertools import count
from weakref import WeakKeyDictionary
from time import perf_counter
import numpy as np
from PySide6.QtGui import QGuiApplication, QImage
from ..recognition.results import DesktopMapping, validate_region
from ..recognition.trace import trace_scope
from .frame import CaptureProvenance, Frame, FrameMetadata


# Tokens identify live Qt screens without retaining their wrappers in a Frame.
_screen_tokens = WeakKeyDictionary()
_token_sequence = count(1)
_MONITOR_KEYS = ('left', 'top', 'width', 'height')


def screen_token(screen):
    if screen is None:
        return None
    if screen not in _screen_tokens:
        _screen_tokens[screen] = next(_token_sequence)
    return _screen_tokens[screen]


def capture_provenance(backend, monitor, region, high_resolution, *, reuse_mss=False):
    descriptor = (screen_token(monitor) if backend == 'Qt'
                  else tuple(monitor[key] for key in _MONITOR_KEYS))
    return CaptureProvenance(backend, descriptor, tuple(region) if region is not None else None,
                             high_resolution, reuse_mss=backend == 'MSS' and reuse_mss)


def rebind_restored_capture(frame):
    """Resolve a saved Qt monitor using its recorded display properties."""
    capture, metadata = frame.capture, frame.metadata
    if capture is None or capture.backend != 'Qt':
        return frame
    matches = []
    if metadata is not None:
        for screen in QGuiApplication.screens():
            geometry = screen.geometry()
            bounds = (geometry.x(), geometry.y(), geometry.width(), geometry.height())
            if (screen.name() == metadata.monitor_name and bounds == metadata.monitor_bounds
                    and screen.devicePixelRatio() == metadata.display_dpr):
                matches.append(screen)
    monitor = screen_token(matches[0]) if len(matches) == 1 else None
    return replace(frame, capture=replace(capture, monitor=monitor))


def capture_monitor(provenance):
    if provenance.backend == 'MSS':
        return dict(zip(_MONITOR_KEYS, provenance.monitor, strict=True))
    if provenance.backend == 'Qt':
        for screen in QGuiApplication.screens():
            if screen_token(screen) == provenance.monitor:
                return screen
    raise ValueError('Capture monitor is unavailable')


def _qt_rgb(qimage):
    """Copy Qt RGBA pixels into owned RGB storage, including padded rows."""
    height, width = qimage.height(), qimage.width()
    rows = np.frombuffer(qimage.constBits(), dtype=np.uint8).reshape(height, qimage.bytesPerLine())
    image = np.empty((height, width, 3), dtype=np.uint8)
    for channel in range(3):
        image[:, :, channel] = rows[:, channel:width * 4:4]
    return image


def _mss_rgb(shot):
    """Copy native MSS BGRA pixels into owned RGB storage."""
    bgra = np.asarray(shot)
    image = np.empty((bgra.shape[0], bgra.shape[1], 3), dtype=np.uint8)
    for channel in range(3):
        image[:, :, channel] = bgra[:, :, 2 - channel]
    return image


@contextmanager
def _measured_close(manager, name):
    capture = manager.__enter__()
    try:
        yield capture
    except BaseException:
        info = sys.exc_info()
        with trace_scope(name):
            suppress = manager.__exit__(*info)
        if not suppress:
            raise
    else:
        with trace_scope(name):
            manager.__exit__(None, None, None)


def monitors(backend):
    if backend == 'Qt':
        return [(f'{s.name()} | {s.geometry().x()},{s.geometry().y()} | {s.geometry().width()}×{s.geometry().height()} | DPR {s.devicePixelRatio():.2f}', s) for s in QGuiApplication.screens()]
    import mss
    with mss.MSS() as capture:
        return [(f'MSS {i} | {m["left"]},{m["top"]} | {m["width"]}×{m["height"]}', dict(m)) for i, m in enumerate(capture.monitors[1:], 1)]


def capture_frame(backend, monitor, region=None, high_resolution=True, *, mss_instance=None):
    """region is monitor-local logical xywh; MSS mappings require an exact Qt match."""
    t = perf_counter()
    if backend == 'Qt':
        screen = monitor
        geo = screen.geometry()
        x, y, w, h = validate_region(region, geo.width(), geo.height())
        with trace_scope('Qt screen grab'):
            pixmap = screen.grabWindow(0, x, y, w, h)
        if pixmap.isNull():
            raise RuntimeError('Qt capture failed; check screen recording permission')
        with trace_scope('Qt RGB conversion'):
            qimage = pixmap.toImage().convertToFormat(QImage.Format.Format_RGBA8888)
            image = _qt_rgb(qimage)
        mapping = DesktopMapping(geo.x()+x, geo.y()+y, w, h, image.shape[1], image.shape[0])
        identity = screen.name()
        monitor_name = identity
        bounds = (geo.x(), geo.y(), geo.width(), geo.height())
        dpr = screen.devicePixelRatio()
    else:
        x, y, w, h = validate_region(region, monitor['width'], monitor['height'])
        import mss
        if sys.platform == 'darwin':
            import mss.darwin
            # MSS 10.2 documents this module option for Retina scaling.
            mss.darwin.IMAGE_OPTIONS = 0 if high_resolution else (mss.darwin.kCGWindowImageBoundsIgnoreFraming | mss.darwin.kCGWindowImageShouldBeOpaque | mss.darwin.kCGWindowImageNominalResolution)
        rect = {'left': monitor['left']+x, 'top': monitor['top']+y, 'width': w, 'height': h}
        if mss_instance is None:
            with trace_scope('MSS initialization'):
                context = mss.MSS()
            manager = _measured_close(context, 'MSS closure')
        else:
            manager = nullcontext(mss_instance)
        with manager as capture:
            with trace_scope('MSS grab'):
                shot = capture.grab(rect)
            with trace_scope('MSS RGB conversion'):
                image = _mss_rgb(shot)
        matches = [s for s in QGuiApplication.screens() if (s.geometry().x(), s.geometry().y(), s.geometry().width(), s.geometry().height()) == (monitor['left'], monitor['top'], monitor['width'], monitor['height'])]
        mapping = DesktopMapping(rect['left'], rect['top'], w, h, image.shape[1], image.shape[0]) if len(matches) == 1 else None
        identity = str(monitor)
        bounds = (monitor['left'], monitor['top'], monitor['width'], monitor['height'])
        monitor_name = matches[0].name() if len(matches) == 1 else None
        dpr = matches[0].devicePixelRatio() if len(matches) == 1 else None
    if w <= 0 or h <= 0:
        raise ValueError('Capture region must be nonempty')
    duration = (perf_counter()-t)*1000
    origin = (mapping.origin_x, mapping.origin_y) if mapping else 'unknown'
    return Frame(image, mapping,
                 f'{backend} | {identity}\nDesktop origin: {origin}; region offset: {x}, {y}; logical size: {w}×{h}\nPixels: {image.shape[1]}×{image.shape[0]}; DPR: {dpr}; scale: {image.shape[1]/w:.3f} × {image.shape[0]/h:.3f}\nCapture: {duration:.1f} ms; desktop mapping: {"available" if mapping else "unavailable (monitor mismatch)"}',
                 capture_provenance(backend, monitor, region, high_resolution,
                                    reuse_mss=mss_instance is not None),
                 FrameMetadata('region capture' if region is not None else 'full-screen capture',
                               capture_duration_ms=duration, monitor_name=monitor_name,
                               monitor_bounds=bounds, display_dpr=dpr))
