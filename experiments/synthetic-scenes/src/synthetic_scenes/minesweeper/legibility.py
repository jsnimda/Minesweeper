"""Opt-in minimum content dimensions for a native grid and its target pitch.

Bounds are geometric estimates, not raster legibility guarantees. The sampled
appearance remains unchanged; only an additional uniform enlargement is used.
"""
import math
from functools import cache

from ..sampling.constants.legibility import EXTENDED_MIN_FLAG_SIZE, EXTENDED_MIN_MINE_SIZE, MAX_EXTENT


def validate_capture_scale(scale):
    if (not isinstance(scale, (tuple, list)) or len(scale) != 2 or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in scale)):
        raise ValueError('legibility_capture_scale must contain two positive finite scales')
    return tuple(scale)


def _minimum_stage(dimensions, pitch_scale):
    return [v * min(1., factor) for v, factor in zip(dimensions, pitch_scale, strict=True)]


def _record(multiplier, sampled_scale, original, capture_scale, pitch_scale, safe):
    native = [v * multiplier for v in original]
    return {'multiplier': multiplier, 'sampled_scale': sampled_scale,
            'original_dimensions': list(original),
            'effective_scale': sampled_scale * multiplier, 'native_dimensions': native,
            'minimum_stage_dimensions': _minimum_stage(native, pitch_scale),
            'final_dimensions': [v * s for v, s in zip(native, capture_scale, strict=True)],
            'within_safe_extent': safe}


def _required(native, target):
    return max(1., *(t / a for a, t in zip(native, target) if a > 0))


def _safe_multiplier(size, half_extents, offset):
    return max(1., min((MAX_EXTENT * size / 2 - abs(d)) / h
                       for h, d in zip(half_extents, offset) if h > 0))


def _safe(size, half_extents, offset):
    return all(h + abs(d) <= MAX_EXTENT * size / 2 + 1e-7
               for h, d in zip(half_extents, offset))


REFERENCE_EM = 256.0
FONT_GLYPHS = "12345678?"


def _measure_normalized_outlines(font, glyphs=FONT_GLYPHS):
    """Measure immutable, tight outline rectangles at the reference em size."""
    from .fonts import tight_glyph_bounds

    return tuple(tuple(v / REFERENCE_EM for v in tight_glyph_bounds(font, char))
                 for char in glyphs)


@cache
def normalized_glyph_bounds(family, bold, glyphs=FONT_GLYPHS):
    """Cache only numeric metrics, never a mutable drawing font or path."""
    from .drawing import font_for

    return _measure_normalized_outlines(font_for(family, REFERENCE_EM, bold), glyphs)


def fit_font(font_factory, *, size, scale, sx, sy, dx, dy, minimum_glyph_height, elevation, capture_scale=(1., 1.),
             outline_bounds=None, pitch_scale=None):
    """Use linear outline dimensions for size and actual centering for safety.

    Microsoft elevation reduces the
    native height; containment is checked in the cell-local coordinates before
    its vertical transform. Bounds estimate geometry, not raster visibility.
    """
    if outline_bounds is None:
        # Standalone diagnostic callers may provide a custom font factory.
        # The board renderer passes cached metrics for its resolved face.
        outline_bounds = _measure_normalized_outlines(font_factory(REFERENCE_EM))
    em = size * scale
    widths = [(r - l) * em * abs(sx) for l, _, r, _ in outline_bounds]
    heights = [(b - t) * em * abs(sy) for _, t, _, b in outline_bounds]
    if (type(minimum_glyph_height) not in (float, int)
            or not math.isfinite(minimum_glyph_height) or minimum_glyph_height <= 0):
        raise ValueError("minimum_glyph_height must be positive and finite")
    native_height = min(heights) * elevation
    offset = (dx * size, dy * size)
    pitch_scale = (1., 1.) if pitch_scale is None else pitch_scale
    effective_height = native_height * min(1., pitch_scale[1])
    required = max(1., minimum_glyph_height / effective_height) if effective_height > 0 else 1.
    # Each outline is centered on the displaced cell center before elevation.
    half_extents = max(widths) / 2, max(heights) / 2
    safe = _safe(size, half_extents, offset)
    cap = _safe_multiplier(size, half_extents, offset)
    multiplier = min(required, cap, 4.) if safe else 1.
    font = font_factory(em * multiplier)
    original = (min(widths), native_height)
    record = _record(multiplier, scale, original, capture_scale, pitch_scale, safe)
    record['minimum_glyph_height'] = minimum_glyph_height
    record['minimum_met'] = record['minimum_stage_dimensions'][1] + 1e-7 >= minimum_glyph_height
    return font, record


def _symbol_bounds(kind, design, base=None):
    """Conservative normalized ink boxes from the canonical drawing primitives.

    Include round stroke caps and asymmetric placements; these boxes are used
    for the containment check, not as rasterized ink masks.
    """
    if kind == 'flag':
        if design == 'google':
            return (.18, .13, .81, .86)
        if design == 'classic':
            return (.20, .19, .75, .7975)
        top = .1675
        return (.23 if base == 'rounded' else .3575, top, .78, .8225)
    return {
        'classic': (.1325, .1325, .8675, .8675),
        'circle': (.25, .25, .75, .75),
        'shaded': (11/96, 11/96, 85/96, 85/96),
        'flower': (.11, .11, .89, .89),
        'cartoon_bomb': (18/96, 11.5/96, 84.5/96, 79/96),
    }[design]


def fit_symbol(kind, options, *, size, pitch, capture_scale, elevation, minimum=None, pitch_scale=None):
    """Uniformly enlarge a symbol, retaining rotation, stretch and displacement.

    Intrinsic axes can rotate relative to the image. Use the smaller scale
    for both dimensions at each measurement, including elevation.
    A rotated enclosing box gives a conservative containment limit.
    """
    x0, y0, x1, y1 = _symbol_bounds(kind, options['design'], options.get('base'))
    sx = options['scale'] * options['sx'] * (-1 if options['flip'] else 1)
    sy = options['scale'] * options['sy']
    c, s = math.cos(math.radians(options['rotation'])), math.sin(math.radians(options['rotation']))
    corners = [(size * ((x-.5)*sx*c - (y-.5)*sy*s),
                size * ((x-.5)*sx*s + (y-.5)*sy*c)) for x in (x0, x1) for y in (y0, y1)]
    half = tuple(max(abs(p[i]) for p in corners) for i in (0, 1))
    offset = (options['dx'] * pitch, options['dy'] * pitch)
    native = ((x1-x0)*size*abs(sx)*elevation, (y1-y0)*size*abs(sy)*elevation)
    pitch_scale = (1., 1.) if pitch_scale is None else pitch_scale
    pitch_scale = (min(pitch_scale),) * 2
    capture_scale = (min(capture_scale),) * 2
    target = minimum if minimum is not None else (EXTENDED_MIN_FLAG_SIZE if kind == 'flag' else EXTENDED_MIN_MINE_SIZE)
    required = _required(_minimum_stage(native, pitch_scale), target)
    multiplier = min(required, _safe_multiplier(size, half, offset))
    safe = _safe(size, tuple(v * multiplier for v in half), offset)
    record = _record(multiplier, options['scale'], native, capture_scale, pitch_scale, safe)
    record['minimum_dimensions'] = list(target)
    record['minimum_met'] = all(a + 1e-7 >= t for a, t in zip(record['minimum_stage_dimensions'], target))
    return record
