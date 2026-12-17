"""A screenshot and its optional desktop coordinate mapping."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..recognition.results import DesktopMapping


@dataclass(frozen=True)
class CaptureProvenance:
    backend: str
    monitor: object
    region: tuple[int, int, int, int] | None
    high_resolution: bool


@dataclass(frozen=True)
class FrameMetadata:
    """Source details copied at acquisition time; monitor bounds are backend-reported."""
    source_type: str
    file_path: str | None = None
    capture_duration_ms: float | None = None
    monitor_name: str | None = None
    monitor_bounds: tuple[int, int, int, int] | None = None
    display_dpr: float | None = None


@dataclass
class Frame:
    image: np.ndarray
    mapping: DesktopMapping | None
    diagnostics: str
    capture: CaptureProvenance | None = None
    metadata: FrameMetadata | None = None

    def __setattr__(self, name, value):
        if name == 'image' and (not isinstance(value, np.ndarray) or value.dtype != np.uint8
                                or value.ndim != 3 or value.shape[2] != 3
                                or not value.flags.c_contiguous or not value.flags.owndata):
            raise ValueError('Frame image must be an independently owned, contiguous uint8 RGB array')
        super().__setattr__(name, value)

    @property
    def size(self):
        return self.image.shape[1], self.image.shape[0]


def valid_frame_mapping(frame: Frame | None) -> bool:
    """Whether a mapping describes this frame in finite desktop logical coordinates."""
    if frame is None or frame.mapping is None:
        return False
    mapping = frame.mapping
    return ((mapping.pixel_width, mapping.pixel_height) == frame.size
            and mapping.pixel_width > 0 and mapping.pixel_height > 0
            and all(isfinite(value) for value in (mapping.origin_x, mapping.origin_y,
                                                  mapping.logical_width, mapping.logical_height))
            and mapping.logical_width > 0 and mapping.logical_height > 0)
