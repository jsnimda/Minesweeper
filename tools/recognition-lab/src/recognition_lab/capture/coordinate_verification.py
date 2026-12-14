"""Session-only, read-only calibration of primary desktop coordinates."""
from dataclasses import dataclass
from math import ceil, floor, isfinite
import sys

from ..gameplay_execution import VerifiedPrimaryMapping
from ..recognition.results import validate_region


@dataclass(frozen=True)
class ScreenInfo:
    identity: int
    name: str
    geometry: tuple[int, int, int, int]
    dpr: float


@dataclass(frozen=True)
class DisplayConfiguration:
    primary_identity: int
    screens: tuple[ScreenInfo, ...]


def _validate(frame, display, mouse_size):
    if frame is None or frame.capture is None or frame.mapping is None:
        raise ValueError('A mapped capture with provenance is required')
    primary = [s for s in display.screens if s.identity == display.primary_identity]
    if len(primary) != 1:
        raise ValueError('Primary monitor identity is ambiguous')
    primary = primary[0]
    x, y, width, height = primary.geometry
    if x != 0 or y != 0 or width <= 0 or height <= 0 or not isfinite(primary.dpr) or primary.dpr <= 0:
        raise ValueError('Primary monitor must have a zero origin and valid geometry and DPR')
    if sum(s.geometry == primary.geometry for s in display.screens) != 1:
        raise ValueError('Primary monitor geometry is ambiguous')
    if tuple(mouse_size) != (width, height):
        raise ValueError('Qt and mouse primary-monitor dimensions differ')
    capture = frame.capture
    if capture.backend == 'Qt':
        if id(capture.monitor) != primary.identity:
            raise ValueError('Capture is not from the primary monitor')
    elif capture.backend == 'MSS':
        monitor = capture.monitor
        if not isinstance(monitor, dict):
            raise ValueError('MSS monitor provenance is invalid')
        try:
            bounds = tuple(monitor[k] for k in ('left', 'top', 'width', 'height'))
        except KeyError as exc:
            raise ValueError('MSS monitor provenance is invalid') from exc
        if bounds != primary.geometry or sum(s.geometry == bounds for s in display.screens) != 1:
            raise ValueError('Capture monitor is secondary or ambiguous')
    else:
        raise ValueError('Unsupported capture backend')
    region = validate_region(capture.region, width, height)
    mapping = frame.mapping
    if ((mapping.origin_x, mapping.origin_y, mapping.logical_width, mapping.logical_height) != region
            or (mapping.pixel_width, mapping.pixel_height) != frame.size
            or mapping.pixel_width <= 0 or mapping.pixel_height <= 0):
        raise ValueError('Capture bounds or pixel dimensions do not match provenance')
    # Qt grabs at screen DPR. On macOS MSS can request either Retina pixels or
    # nominal logical pixels; on other platforms its high-resolution switch has
    # no effect and MSS returns the requested monitor coordinates in pixels.
    expected_scale = (primary.dpr if capture.backend == 'Qt' or
                      (sys.platform == 'darwin' and capture.high_resolution) else 1)
    expected_width = region[2] * expected_scale
    expected_height = region[3] * expected_scale
    if (mapping.pixel_width not in (floor(expected_width), ceil(expected_width))
            or mapping.pixel_height not in (floor(expected_height), ceil(expected_height))):
        raise ValueError('Screenshot scale is inconsistent with the capture mode or monitor DPR')
    return primary


class CoordinateVerification:
    """Collect stable samples in four outer quadrants; never persist calibration."""
    def __init__(self):
        self.invalidate('Not calibrated')

    def invalidate(self, reason='Display configuration changed'):
        self.configuration = None
        self.samples = set()
        self._previous = None
        self.status = reason

    def begin(self, frame, display, mouse_size):
        self.invalidate()
        try:
            _validate(frame, display, mouse_size)
        except ValueError as exc:
            self.status = str(exc)
            raise
        self.configuration = display
        self.status = 'Move the cursor to each outer quadrant and pause'

    def _current(self, frame, display, mouse_size):
        if self.configuration is None:
            raise ValueError(self.status)
        if display != self.configuration:
            self.invalidate('Display configuration changed; recalibration required')
            raise ValueError(self.status)
        try:
            return _validate(frame, display, mouse_size)
        except ValueError as exc:
            self.invalidate(str(exc))
            raise

    def add_sample(self, frame, display, mouse_size, qt_before, mouse, qt_after):
        primary = self._current(frame, display, mouse_size)
        points = (qt_before, mouse, qt_after)
        if any(len(p) != 2 or not all(isfinite(v) for v in p) for p in points):
            self.invalidate('Invalid cursor sample')
            raise ValueError(self.status)
        close = lambda a, b: all(abs(x - y) <= 2 for x, y in zip(a, b))
        if not close(qt_before, qt_after):
            self._previous = None
            self.status = 'Cursor moving; pause in an outer quadrant'
            return
        if self._previous is None or not close(self._previous[0], qt_after) or not close(self._previous[1], mouse):
            self._previous = (qt_after, mouse)
            self.status = 'Waiting for a stable cursor sample'
            return
        self._previous = (qt_after, mouse)
        if not close(qt_before, mouse) or not close(qt_after, mouse):
            self.invalidate('Qt and mouse coordinates disagree by more than 2 pixels')
            raise ValueError(self.status)
        _, _, width, height = primary.geometry
        x, y = qt_after
        if not (0 <= x < width and 0 <= y < height):
            self.status = 'Cursor is outside the primary monitor'
            return
        horizontal = 0 if x <= width * .25 else 1 if x >= width * .75 else None
        vertical = 0 if y <= height * .25 else 1 if y >= height * .75 else None
        if horizontal is not None and vertical is not None:
            self.samples.add((horizontal, vertical))
        self.status = (f'Verified: all 4 quadrants sampled' if len(self.samples) == 4 else
                       f'Calibration: {len(self.samples)}/4 outer quadrants sampled')

    def verified_mapping(self, frame, display, mouse_size):
        primary = self._current(frame, display, mouse_size)
        if len(self.samples) != 4:
            raise ValueError('Insufficient stable samples across the four outer quadrants')
        return VerifiedPrimaryMapping(primary.geometry[2], primary.geometry[3], True)
