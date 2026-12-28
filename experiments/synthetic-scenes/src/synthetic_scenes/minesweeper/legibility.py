"""Opt-in minimum content dimensions for a native grid and its final capture.

Bounds are geometric estimates, not raster legibility guarantees. The sampled
appearance remains unchanged; only an additional uniform enlargement is used.
"""
import math
from functools import cache

from ..sampling.constants.legibility import MAX_EXTENT
MIN_FLAG = (3.0, 5.0)
MIN_MINE = (5.0, 5.0)


def validate_capture_scale(scale):
    if (not isinstance(scale, (tuple, list)) or len(scale) != 2 or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in scale)):
        raise ValueError('legibility_capture_scale must contain two positive finite scales')
    return tuple(scale)


def _record(multiplier, sampled_scale, native, final, target, safe):
    return {'multiplier': multiplier, 'sampled_scale': sampled_scale,
            'effective_scale': sampled_scale * multiplier, 'native_dimensions': list(native),
            'final_dimensions': list(final), 'minimum_dimensions': list(target),
            'minimum_met': all(min(a, b) + 1e-7 >= t for a, b, t in zip(native, final, target)),
            'within_safe_extent': safe}


def _required(native, final, target):
    return max(1., *(t / min(a, b) for a, b, t in zip(native, final, target) if min(a, b) > 0))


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
    import skia

    font.setHinting(skia.FontHinting.kNone)
    font.setEmbeddedBitmaps(False)
    result = []
    for char in glyphs:
        glyph = font.unicharToGlyph(ord(char))
        path = font.getPath(glyph) if glyph else None
        if path is None or path.isEmpty():
            raise ValueError(f"No outline for required glyph {char!r}")
        rect = path.computeTightBounds()
        bounds = tuple(v / REFERENCE_EM for v in (
            rect.left(), rect.top(), rect.right(), rect.bottom(),
        ))
        left, top, right, bottom = bounds
        if not all(math.isfinite(v) for v in bounds) or right <= left or bottom <= top:
            raise ValueError(f"Invalid outline bounds for required glyph {char!r}")
        result.append(bounds)
    return tuple(result)


@cache
def normalized_glyph_bounds(family, bold, glyphs=FONT_GLYPHS):
    """Cache only numeric metrics, never a mutable drawing font or path."""
    from .drawing import font_for

    return _measure_normalized_outlines(font_for(family, REFERENCE_EM, bold), glyphs)


def fit_font(font_factory, *, size, scale, sx, sy, dx, dy, minimum_glyph_height, elevation, capture_scale=(1., 1.),
             outline_bounds=None):
    """Use linear outline dimensions for size and actual centering for safety.

    Microsoft elevation reduces the
    native height; containment is checked in the cell-local coordinates before
    its vertical transform. Bounds estimate geometry, not raster visibility.
    """
    import skia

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
    required = max(1., minimum_glyph_height / native_height) if native_height > 0 else 1.
    cap = _safe_multiplier(size, (max(widths) / 2, max(heights) / 2), offset)

    def positioned_font(multiplier):
        pixels = em * multiplier
        font = font_factory(pixels)
        # font_text() centers using measureText(), so use that same origin,
        # but test the outline extent rather than its inflated metric box.
        limit = MAX_EXTENT * size / 2 + 1e-7
        for char, (left, top, right, bottom) in zip(FONT_GLYPHS, outline_bounds, strict=True):
            rect = skia.Rect()
            font.measureText(char, bounds=rect)
            cx = (rect.left() + rect.right()) / 2
            cy = (rect.top() + rect.bottom()) / 2
            xs = (offset[0] + (left * pixels - cx) * sx,
                  offset[0] + (right * pixels - cx) * sx)
            ys = (offset[1] + (top * pixels - cy) * sy,
                  offset[1] + (bottom * pixels - cy) * sy)
            if not all(abs(v) <= limit for v in (*xs, *ys)):
                return font, False
        return font, True

    multiplier = 1.
    font, safe = positioned_font(multiplier)
    candidate = min(required, cap, 4.)
    if candidate > 1. and safe:
        corrected, contained = positioned_font(candidate)
        if contained:
            multiplier, font = candidate, corrected
        else:
            # Only the safety check needs refinement: hinting may change the
            # metric-based drawing origin as the font size changes. Retain the
            # last verified safe size, never shrink or accept an unsafe increase.
            low, high = 1., candidate
            for _ in range(8):
                mid = (low + high) / 2
                corrected, contained = positioned_font(mid)
                if contained:
                    low, font = mid, corrected
                else:
                    high = mid
            multiplier = low
    native = (min(widths) * multiplier, native_height * multiplier)
    return font, {
        'multiplier': multiplier, 'sampled_scale': scale, 'effective_scale': scale * multiplier,
        'native_dimensions': list(native),
        'final_dimensions': [v * s for v, s in zip(native, capture_scale, strict=True)],
        'minimum_glyph_height': minimum_glyph_height,
        'minimum_met': native[1] + 1e-7 >= minimum_glyph_height,
        'within_safe_extent': safe,
    }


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


def fit_symbol(kind, options, *, size, pitch, capture_scale, elevation):
    """Uniformly enlarge a symbol, retaining rotation, stretch and displacement.

    Estimate dimensions in the symbol's intrinsic axes. Use the smaller capture
    and elevation factor for both axes so rotation cannot inflate the estimate.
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
    final = tuple(v * min(capture_scale) for v in native)
    target = MIN_FLAG if kind == 'flag' else MIN_MINE
    multiplier = min(_required(native, final, target), _safe_multiplier(size, half, offset))
    return _record(multiplier, options['scale'], tuple(v*multiplier for v in native), tuple(v*multiplier for v in final),
                   target, _safe(size, tuple(v*multiplier for v in half), offset))
