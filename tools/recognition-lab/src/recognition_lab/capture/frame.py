"""A screenshot and its optional desktop coordinate mapping."""
from dataclasses import dataclass

import numpy as np

from ..recognition.results import DesktopMapping


@dataclass(frozen=True)
class CaptureProvenance:
    backend: str
    monitor: object
    region: tuple[int, int, int, int] | None
    high_resolution: bool


@dataclass
class Frame:
    image: np.ndarray
    mapping: DesktopMapping | None
    diagnostics: str
    capture: CaptureProvenance | None = None

    def __setattr__(self, name, value):
        if name == 'image' and (not isinstance(value, np.ndarray) or value.dtype != np.uint8
                                or value.ndim != 3 or value.shape[2] != 3
                                or not value.flags.c_contiguous or not value.flags.owndata):
            raise ValueError('Frame image must be an independently owned, contiguous uint8 RGB array')
        super().__setattr__(name, value)

    @property
    def size(self):
        return self.image.shape[1], self.image.shape[0]
