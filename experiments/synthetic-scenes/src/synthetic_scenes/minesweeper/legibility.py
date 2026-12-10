"""Opt-in minimum content dimensions for a native grid and its final capture.

Bounds are geometric estimates, not raster legibility guarantees. The sampled
appearance remains unchanged; only an additional uniform enlargement is used.
"""
import math

MIN_GLYPH_HEIGHT = 5.0
MIN_GLYPH_WIDTH = 3.0
MIN_FLAG = (3.0, 5.0)
MIN_MINE = (5.0, 5.0)
MAX_EXTENT = .90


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


def fit_font(font_factory, *, size, scale, sx, sy, dx, dy, capture_scale, elevation):
    """Measure all glyphs; digit 1 is exempt from the multi-stroke width target."""
    import skia
    def measure(multiplier):
        font = font_factory(size * scale * multiplier)
        bounds = []
        for char in '12345678?':
            rect = skia.Rect()
            font.measureText(char, bounds=rect)
            bounds.append((rect.width() * abs(sx), rect.height() * abs(sy)))
        native = (min(w for w, _ in bounds[1:]), min(h for _, h in bounds) * elevation)
        final = tuple(v * s for v, s in zip(native, capture_scale))
        half = (max(w for w, _ in bounds) / 2, max(h for _, h in bounds) / 2)
        return font, native, final, half

    target = (MIN_GLYPH_WIDTH, MIN_GLYPH_HEIGHT)
    offset = (dx * size, dy * size)
    original = measure(1.)
    result = original
    multiplier = 1.
    def meets(measured):
        return all(min(a, b) + 1e-7 >= t for a, b, t in zip(measured[1], measured[2], target))

    if not meets(original) and _safe(size, original[3], offset):
        # Measure the actual font at its corrected size: small-font hinting can
        # make a linear extrapolation inaccurate. Bracket the first successful
        # or unsafe size, then refine. The 4x guard bounds degenerate glyph cases.
        upper = min(4., max(1.1, _required(original[1], original[2], target)))
        while True:
            candidate = measure(upper)
            if meets(candidate) or not _safe(size, candidate[3], offset) or upper == 4.:
                break
            multiplier, result = upper, candidate
            upper = min(4., upper * 1.5)
        if _safe(size, candidate[3], offset) and not meets(candidate):
            multiplier, result = upper, candidate
        else:
            low, high = multiplier, upper
            # Keep the smallest measured passing size, or the largest safe
            # size if the target cannot fit. Never shrink sampled content.
            passing = (upper, candidate) if meets(candidate) and _safe(size, candidate[3], offset) else None
            for _ in range(8):
                mid = (low + high) / 2
                candidate = measure(mid)
                if not _safe(size, candidate[3], offset):
                    high = mid
                elif meets(candidate):
                    high, passing = mid, (mid, candidate)
                else:
                    low, result = mid, candidate
            multiplier = low
            if passing is not None:
                multiplier, result = passing
    return result[0], _record(multiplier, scale, result[1], result[2], target, _safe(size, result[3], offset))


def _symbol_bounds(kind, design, base=None):
    """Conservative normalized ink boxes from the canonical drawing primitives.

    Include round stroke caps and asymmetric placements; these boxes are used
    for the containment check, not as rasterized ink masks.
    """
    if kind == 'flag':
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
