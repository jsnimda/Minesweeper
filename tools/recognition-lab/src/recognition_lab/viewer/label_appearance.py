"""Shared label appearance modes and bounded background contrast estimation."""
from math import sqrt

import numpy as np


PLAIN = 'plain'
BACKGROUND = 'background'
ADAPTIVE = 'adaptive'
LABEL_APPEARANCES = (PLAIN, BACKGROUND, ADAPTIVE)
LABEL_APPEARANCE_LABELS = (
    ('Plain white', PLAIN),
    ('Black background', BACKGROUND),
    ('Adaptive', ADAPTIVE),
)
DEFAULT_LABEL_APPEARANCE = ADAPTIVE

LABEL_BACKGROUND_COLOR = 0xB3000000
LABEL_BACKGROUND_PADDING_PX = 1.5

# sRGB conversion constants for relative luminance.
_LINEAR_THRESHOLD = 0.04045
_SAMPLE_FRACTIONS = (0.25, 0.5, 0.75)


_APPEARANCE_ALIASES = {
    'plain': PLAIN, 'plain_white': PLAIN, 'white': PLAIN,
    'background': BACKGROUND, 'black_background': BACKGROUND, 'black': BACKGROUND,
    'adaptive': ADAPTIVE,
}


def normalize_label_appearance(value):
    return _APPEARANCE_ALIASES.get(value, DEFAULT_LABEL_APPEARANCE)


def _linear_channel(channel):
    value = max(0.0, min(255.0, float(channel))) / 255.0
    if value <= _LINEAR_THRESHOLD:
        return value / 12.92
    return ((value + 0.055) / 1.055) ** 2.4


def relative_luminance(rgb):
    """Standard WCAG relative luminance of an sRGB colour."""
    r, g, b = (float(value) for value in rgb[:3])
    return 0.2126 * _linear_channel(r) + 0.7152 * _linear_channel(g) + 0.0722 * _linear_channel(b)


def contrast_ratio(foreground_luminance, background_luminance):
    light = max(foreground_luminance, background_luminance)
    dark = min(foreground_luminance, background_luminance)
    return (light + 0.05) / (dark + 0.05)


def composite_over(background, color_argb):
    """Composite one straight-alpha ARGB fill over an RGB background."""
    alpha = ((int(color_argb) >> 24) & 0xFF) / 255.0
    if alpha <= 0:
        return tuple(float(value) for value in background[:3])
    foreground = ((int(color_argb) >> 16) & 0xFF,
                  (int(color_argb) >> 8) & 0xFF,
                  int(color_argb) & 0xFF)
    return tuple(alpha * fg + (1.0 - alpha) * bg
                 for fg, bg in zip(foreground, background[:3]))


def choose_adaptive_foreground(background, opacity=1.0):
    """Choose opaque black or white text, or white on an exact contrast tie."""
    background = tuple(float(value) for value in background[:3])
    opacity = max(0.0, min(1.0, float(opacity)))
    if opacity >= 1.0:
        luminance = relative_luminance(background)
        black = contrast_ratio(0.0, luminance)
        white = contrast_ratio(1.0, luminance)
    else:
        background_luminance = relative_luminance(background)
        black_rgb = composite_over(background, round(opacity * 255) << 24)
        white_rgb = composite_over(background, (round(opacity * 255) << 24) | 0xFFFFFF)
        black = contrast_ratio(relative_luminance(black_rgb), background_luminance)
        white = contrast_ratio(relative_luminance(white_rgb), background_luminance)
    # Stable tie-breaking rule: white wins exact contrast ties.
    return 0xFFFFFFFF if white + 1e-12 >= black else 0xFF000000


def _rect_tuple(rect):
    if hasattr(rect, 'left'):
        return (float(rect.left()), float(rect.top()), float(rect.right()), float(rect.bottom()))
    return tuple(float(value) for value in rect)


class LabelBackdrop:
    """Per-paint source sampler and ordered cell-fill composite.

    Holds only borrowed source pixels and fills for the current paint. Callers
    create it per visualization invocation and release it with that callback.
    """

    def __init__(self, source=None, *, base_color=(255.0, 255.0, 255.0)):
        self.source = source
        self.base_color = tuple(float(value) for value in base_color[:3])
        self._source_array = None
        self._source_unavailable = False
        self._fills = {}
        self._ordered_fills = []
        self._fill_buckets = {}
        self._bucket_size = None
        self._estimates = {}

    def clear(self):
        self.source = None
        self._source_array = None
        self._source_unavailable = False
        self._fills.clear()
        self._ordered_fills.clear()
        self._fill_buckets.clear()
        self._bucket_size = None
        self._estimates.clear()

    def record_fill(self, rect, color_argb):
        key = _rect_tuple(rect)
        color_argb = int(color_argb)
        index = len(self._ordered_fills)
        self._ordered_fills.append((key, color_argb))
        self._fills.setdefault(key, []).append(color_argb)
        width = abs(key[2] - key[0])
        height = abs(key[3] - key[1])
        if self._bucket_size is None:
            self._bucket_size = max(width, height, 1.0)
        bucket = self._bucket_size
        if bucket > 0:
            x0 = int(key[0] // bucket)
            x1 = int(key[2] // bucket)
            y0 = int(key[1] // bucket)
            y1 = int(key[3] // bucket)
            for bx in range(x0, x1 + 1):
                for by in range(y0, y1 + 1):
                    self._fill_buckets.setdefault((bx, by), []).append(index)
        self._estimates.clear()

    def fills_for(self, rect):
        return tuple(self._fills.get(_rect_tuple(rect), ()))

    def _array(self):
        if self.source is None or self._source_unavailable:
            return None
        if self._source_array is None:
            try:
                array = np.asarray(self.source)
            except Exception:
                self._source_unavailable = True
                return None
            if array.ndim < 2 or array.shape[0] == 0 or array.shape[1] == 0:
                self._source_unavailable = True
                return None
            if array.ndim == 2:
                array = np.repeat(array[:, :, None], 3, axis=2)
            elif array.shape[2] == 1:
                array = np.repeat(array, 3, axis=2)
            elif array.shape[2] > 3:
                array = array[..., :3]
            elif array.shape[2] < 3:
                array = np.repeat(array[:, :, :1], 3, axis=2)
            self._source_array = array
        return self._source_array

    def _sample_indices(self, array, bounds):
        height, width = array.shape[:2]
        left, top, right, bottom = _rect_tuple(bounds)
        if right <= left:
            right = left + 1.0
        if bottom <= top:
            bottom = top + 1.0
        xs = sorted({min(width - 1, max(0, int(left + (right - left) * f)))
                     for f in _SAMPLE_FRACTIONS})
        ys = sorted({min(height - 1, max(0, int(top + (bottom - top) * f)))
                     for f in _SAMPLE_FRACTIONS})
        return xs, ys

    def _source_average(self, bounds):
        array = self._array()
        if array is None:
            return self.base_color
        xs, ys = self._sample_indices(array, bounds)
        mean = array[np.ix_(ys, xs)].astype(np.float64, copy=False).mean(axis=(0, 1))
        return tuple(max(0.0, min(255.0, float(value))) for value in mean)

    def _source_samples(self, bounds):
        array = self._array()
        if array is None:
            return [(None, None, self.base_color)]
        xs, ys = self._sample_indices(array, bounds)
        samples = []
        for y in ys:
            for x in xs:
                pixel = array[y, x]
                samples.append((x + 0.5, y + 0.5,
                                (max(0.0, min(255.0, float(pixel[0]))),
                                 max(0.0, min(255.0, float(pixel[1]))),
                                 max(0.0, min(255.0, float(pixel[2]))))))
        return samples

    def _candidate_fills(self, bounds):
        if not self._ordered_fills:
            return ()
        left, top, right, bottom = bounds
        indices = set()
        bucket = self._bucket_size or 1.0
        x0 = int(left // bucket)
        x1 = int(right // bucket)
        y0 = int(top // bucket)
        y1 = int(bottom // bucket)
        for bx in range(x0, x1 + 1):
            for by in range(y0, y1 + 1):
                indices.update(self._fill_buckets.get((bx, by), ()))
        if not indices:
            indices = range(len(self._ordered_fills))
        candidates = []
        for index in sorted(indices):
            rect, color = self._ordered_fills[index]
            if rect[0] < right and rect[2] > left and rect[1] < bottom and rect[3] > top:
                candidates.append((rect, color))
        return tuple(candidates)

    def estimate(self, bounds, cell_bounds=None):
        """Return estimated composited RGB behind a label region.

        A bounded 3x3 point grid is sampled from the prepared source image.
        Recorded fills are composited in paint order; uniformly covering cell
        fills use the source average, while partial/overlapping fills are
        composited per sample point and then averaged.
        """
        key = (_rect_tuple(bounds),
               None if cell_bounds is None else _rect_tuple(cell_bounds))
        cached = self._estimates.get(key)
        if cached is not None:
            return cached
        bounds_tuple = _rect_tuple(bounds)
        exact_key = _rect_tuple(cell_bounds) if cell_bounds is not None else bounds_tuple
        candidates = self._candidate_fills(bounds_tuple)
        if not candidates:
            color = self._source_average(bounds_tuple)
        elif all(rect == exact_key for rect, _ in candidates):
            color = self._source_average(bounds_tuple)
            for _, fill in candidates:
                color = composite_over(color, fill)
        else:
            results = []
            for x, y, base in self._source_samples(bounds_tuple):
                color = base
                if x is not None:
                    for rect, fill in candidates:
                        if rect[0] <= x <= rect[2] and rect[1] <= y <= rect[3]:
                            color = composite_over(color, fill)
                results.append(color)
            color = tuple(sum(value[channel] for value in results) / len(results)
                          for channel in range(3))
        self._estimates[key] = color
        return color

def adaptive_contrast_foreground(background, opacity=1.0):
    """Expose the chosen black/white ARGB foreground as a small helper."""
    return choose_adaptive_foreground(background, opacity)


def contrast_threshold():
    """Luminance where black and white have equal contrast, for documentation/tests."""
    return sqrt(0.0525) - 0.05
