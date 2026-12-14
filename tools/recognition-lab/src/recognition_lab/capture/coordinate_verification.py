"""Validate capture mapping against the current primary display and mouse bounds."""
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


def validate_primary_mapping(frame, display, mouse_size):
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
    return VerifiedPrimaryMapping(width, height, True)
