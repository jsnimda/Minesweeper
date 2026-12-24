"""A screenshot and its optional desktop coordinate mapping."""
from dataclasses import dataclass
from math import isfinite

import numpy as np

from ..recognition.results import DesktopMapping


@dataclass(frozen=True)
class CaptureProvenance:
    """Capture settings with a session-local Qt token or immutable MSS bounds."""
    backend: str
    monitor: int | tuple[int, int, int, int] | None
    region: tuple[int, int, int, int] | None
    high_resolution: bool
    reuse_mss: bool = False

    def __post_init__(self):
        if type(self.reuse_mss) is not bool:
            raise ValueError('MSS reuse provenance must be a boolean')
        if self.monitor is not None and type(self.monitor) is not int:
            if type(self.monitor) is not tuple or len(self.monitor) != 4 or not all(
                    type(value) is int for value in self.monitor):
                raise ValueError('Expected a Qt screen token or MSS monitor bounds')
        if self.region is not None:
            object.__setattr__(self, 'region', tuple(self.region))



@dataclass(frozen=True)
class FrameMetadata:
    """Source details copied at acquisition time; monitor bounds are backend-reported."""
    source_type: str
    file_path: str | None = None
    capture_duration_ms: float | None = None
    monitor_name: str | None = None
    monitor_bounds: tuple[int, int, int, int] | None = None
    display_dpr: float | None = None

    def __post_init__(self):
        if self.monitor_bounds is not None:
            object.__setattr__(self, 'monitor_bounds', tuple(self.monitor_bounds))



@dataclass(frozen=True, eq=False)
class Frame:
    """One acquisition. Transfer the owned RGB buffer without writable aliases.

    Construction freezes the array in place. NumPy's write flag guards ordinary
    writes, but an owner can deliberately re-enable writes or change array
    metadata. Callers must also discard any pre-existing writable views.
    """
    image: np.ndarray
    mapping: DesktopMapping | None
    diagnostics: str
    capture: CaptureProvenance | None = None
    metadata: FrameMetadata | None = None

    def __post_init__(self):
        value = self.image
        if (not isinstance(value, np.ndarray) or value.dtype != np.uint8
                or value.ndim != 3 or value.shape[2] != 3
                or not value.flags.c_contiguous or not value.flags.owndata):
            raise ValueError('Frame image must be an independently owned, contiguous uint8 RGB array')
        value.setflags(write=False)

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
