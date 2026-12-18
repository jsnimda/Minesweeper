"""Display sampling configuration and physical-magnification selection.

Selection names describe desired algorithms; rendering support is separate.
"""
from dataclasses import dataclass
import math

from .viewport import physical_scale


DOWNSAMPLING_FILTERS = frozenset(('nearest', 'bilinear', 'mipmap'))
UPSAMPLING_FILTERS = frozenset(('nearest', 'bilinear', 'antialiased_nearest'))


@dataclass(frozen=True)
class SamplingConfig:
    downsampling: str = 'mipmap'
    upsampling: str = 'adaptive'
    moderate_filter: str = 'antialiased_nearest'
    high_filter: str = 'nearest'
    transition_percent: float = 400.0
    prefer_integer_nearest: bool = True

    def __post_init__(self):
        if self.downsampling not in DOWNSAMPLING_FILTERS:
            raise ValueError('invalid downsampling filter')
        if self.upsampling not in UPSAMPLING_FILTERS | {'adaptive'}:
            raise ValueError('invalid upsampling filter')
        if self.moderate_filter not in UPSAMPLING_FILTERS or self.high_filter not in UPSAMPLING_FILTERS:
            raise ValueError('invalid adaptive filter')
        if (isinstance(self.transition_percent, bool) or not isinstance(self.transition_percent, (int, float))
                or not math.isfinite(self.transition_percent) or not 100.01 <= self.transition_percent <= 100000
                or round(self.transition_percent, 2) != self.transition_percent):
            raise ValueError('transition percentage must be 100.01–100000 with at most two decimal places')
        if not isinstance(self.prefer_integer_nearest, bool):
            raise ValueError('integer preference must be boolean')


def select_sampling(config: SamplingConfig, logical_zoom: float, dpr: float) -> str:
    """Select the display filter using physical pixels per source pixel."""
    magnification = physical_scale(logical_zoom, dpr)
    if magnification < 1:
        return config.downsampling
    if magnification == 1:
        return 'nearest'
    if config.upsampling != 'adaptive':
        return config.upsampling
    nearest_integer = round(magnification)
    if (config.prefer_integer_nearest and nearest_integer >= 2
            and math.isclose(magnification, nearest_integer, rel_tol=0, abs_tol=1e-6)):
        return 'nearest'
    if magnification < config.transition_percent / 100:
        return config.moderate_filter
    return config.high_filter
