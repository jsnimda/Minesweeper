"""Numeric control size diagnostics, independent of grid-symbol correction.

Measure the drawing font's unhinted outlines or the Classic polygons at
native and expected captured resolutions. These are geometric estimates,
not a guarantee of raster legibility after blur or compression.
"""
from functools import cache
import math

from .legibility import REFERENCE_EM, normalized_glyph_bounds, validate_capture_scale
from .seven_segment import (DEFAULT_SEVEN_SEGMENT_GEOMETRY, SEGMENT_ACTIVE,
                            character_segments, character_slots, display_geometry)

MAX_NUMERIC_SCALE = 8.0


def validate_numeric_scale(scale):
    if type(scale) not in (int, float) or not 1 <= scale <= MAX_NUMERIC_SCALE:
        raise ValueError('numeric_scale must be between 1 and 8')


def minimum_dimensions(character, min_height, min_width):
    """Width/height targets; 1 and punctuation have intrinsically narrow ink."""
    if character == '1':
        return min(1., min_width), min_height
    if character == '-':
        return min(2., min_width), min(1., min_height)
    if character == ':':
        return min(1.5, min_width), min(3., min_height)
    return min_width, min_height


def _dimensions(points):
    xs, ys = zip(*points)
    return max(xs)-min(xs), max(ys)-min(ys)


def classic_dimensions(text, height, zoom, geometry=DEFAULT_SEVEN_SEGMENT_GEOMETRY):
    """Return glyph dimensions and a conservative segment/dot thickness."""
    _, digit_height, width, _, _ = display_geometry(height, text, zoom, geometry=geometry)
    thickness = geometry.thickness_ratio * width / (1 + abs(math.tan(math.radians(geometry.slant_degrees))))
    result = []
    for ch, (slot, base_width) in zip(text, character_slots(text, 0., 0., width, digit_height, geometry), strict=True):
        segments = character_segments(ch, slot[0], slot[1], base_width, digit_height, geometry)
        points = [point for index in SEGMENT_ACTIVE[ch] for point in segments[int(index)]]
        result.append((_dimensions(points), thickness))
    return result


@cache
def _colon_dot_dimensions(family, bold):
    """Estimate the smaller dot from occupied rows of the unhinted reference outline.

    The 256-em reference sampling uses point containment, not small-size font
    metrics. A colon without two separated marks is unsuitable for supervision.
    """
    import skia
    from .drawing import font_for

    font = font_for(family, REFERENCE_EM, bold)
    font.setHinting(skia.FontHinting.kNone)
    font.setEmbeddedBitmaps(False)
    glyph = font.unicharToGlyph(ord(':'))
    path = font.getPath(glyph) if glyph else None
    if path is None or path.isEmpty():
        raise ValueError('No outline for required glyph \':\'')
    box = path.computeTightBounds()
    groups = []
    current = []
    for y in range(math.floor(box.top()), math.ceil(box.bottom())):
        xs = [x for x in range(math.floor(box.left()), math.ceil(box.right()))
              if path.contains(x + .5, y + .5)]
        if xs:
            current.append((y, min(xs), max(xs)))
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    if len(groups) != 2:
        raise ValueError('Numeric colon does not have two separated outline marks')
    # A reference pixel is small compared with a 256-pixel em. Round down
    # one reference pixel for a conservative estimate of the sampled extent.
    return (min(max(row[2] for row in group)-min(row[1] for row in group) for group in groups) / REFERENCE_EM,
            min(group[-1][0]-group[0][0] for group in groups) / REFERENCE_EM)


def font_dimensions(text, font, family, bold):
    """Tight reference outline bounds scaled by the actual drawing font."""
    from .numeric_typography import NumericFont
    if isinstance(font, NumericFont):
        sx, sy = font.font.getSize() * font.sx, font.font.getSize() * font.sy
    else:
        sx, sy = font.getSize() * font.getScaleX(), font.getSize()
    result = []
    for ch in text:
        left, top, right, bottom = normalized_glyph_bounds(family, bold, ch)[0]
        dimensions = (sx*(right-left), sy*(bottom-top))
        feature = None
        if ch == ':':
            dx, dy = _colon_dot_dimensions(family, bold)
            feature = (dx*sx, dy*sy)
        result.append((dimensions, feature))
    return result


def assess_dimensions(text, dimensions, capture_scale, *, min_height=5., min_width=3.):
    """Return per-character measurements and the required uniform multiplier."""
    sx, sy = validate_capture_scale(capture_scale)
    measurements = []
    required = 1.
    for ch, (native, feature) in zip(text, dimensions, strict=True):
        target = minimum_dimensions(ch, min_height, min_width)
        captured = (native[0]*sx, native[1]*sy)
        entries = [(native, captured, target)]
        record = {'character': ch, 'native': list(native), 'captured': list(captured), 'minimum': list(target)}
        if feature is not None:
            if isinstance(feature, (int, float)):
                feature = (feature, feature)
            final_feature = (feature[0]*sx, feature[1]*sy)
            # Require a pixel of nominal segment thickness or individual dot extent.
            feature_target = (min(1., min_width), min(1., min_height))
            entries.append((feature, final_feature, feature_target))
            record.update(feature_native=list(feature), feature_captured=list(final_feature),
                          feature_minimum=list(feature_target))
        for original, final, minimum in entries:
            for a, b, t in zip(original, final, minimum):
                if not math.isfinite(a) or a <= 0:
                    raise ValueError('Numeric glyph has no measurable outline extent')
                required = max(required, t/min(a,b))
        measurements.append(record)
    return {'characters': measurements, 'required_multiplier': required, 'minimum_met': required <= 1.+1e-7}


def assess_gaps(bounds, capture_scale, minimum):
    sx, _ = validate_capture_scale(capture_scale)
    gaps = [b[0] - a[2] for a, b in zip(bounds, bounds[1:])]
    captured = [gap * sx for gap in gaps]
    required = max([1.] + [minimum / min(a, b) if min(a, b) > 0 else math.inf
                           for a, b in zip(gaps, captured) if min(a, b) < minimum - 1e-7])
    return {'native': gaps, 'captured': captured, 'minimum': minimum}, required


def measure_layout(style, layout, component, text, capture_scale, *, min_height=5., min_width=3., min_gap=0.):
    """Measure the same font/geometry and content height used by the style."""
    from .numeric_appearance import container_insets
    from .numeric_typography import make_numeric_font
    from .geometry import scaled_measurement

    appearance = layout.get('numeric_appearance')
    zoom = layout['zoom']
    numeric_zoom = layout.get('numeric_zoom', zoom)
    _, py = container_insets(appearance, zoom)
    box = layout[component]
    height = box[3]-box[1]-2*py
    bounds = []
    if style == 'classic':
        geometry = (appearance.geometry if appearance is not None else None) or DEFAULT_SEVEN_SEGMENT_GEOMETRY
        dimensions = classic_dimensions(text, height, numeric_zoom, geometry)
        if min_gap:
            _, digit_height, width, _, _ = display_geometry(height, text, numeric_zoom, geometry=geometry)
            for ch, (slot, base_width) in zip(text, character_slots(text, 0., 0., width, digit_height, geometry), strict=True):
                segments = character_segments(ch, slot[0], slot[1], base_width, digit_height, geometry)
                points = [p for index in SEGMENT_ACTIVE[ch] for p in segments[int(index)]]
                xs, ys = zip(*points)
                bounds.append((min(xs), min(ys), max(xs), max(ys)))
    else:
        typography = layout.get('numeric_typography')
        native_gap = layout.get('numeric_min_ink_gap', 0.)
        family = {'windows7': 'Arimo', 'microsoft': 'Arimo', 'google': 'Arimo', 'flat': 'Cousine', 'rounded': 'Nunito'}[style]
        if style == 'windows7':
            from .regions.windows7 import _display_font_and_spacing
            font, spacing = _display_font_and_spacing(height-2*scaled_measurement(2, numeric_zoom), typography, min_ink_gap=native_gap)
        elif style == 'microsoft':
            from .regions.microsoft_controls import numeric_font_and_spacing
            font, spacing = numeric_font_and_spacing(numeric_zoom, height, typography, min_ink_gap=native_gap)
        else:
            size = 16 if style == 'flat' else 18
            font, spacing = make_numeric_font(family, size*numeric_zoom, typography, max_ink_height=layout['icon_size'], min_ink_gap=native_gap)
        family = (typography.font_family if typography is not None else None) or family
        bold = typography is not None and typography.font_weight == 700
        dimensions = font_dimensions(text, font, family, bold)
        if min_gap:
            from .numeric_typography import NumericFont, positioned_glyphs
            if not isinstance(font, NumericFont):
                # Measure uncorrected native runs as well; only the explicit
                # layout option changes drawing and inter-character positions.
                font = NumericFont(font, family, bold, 1., 1., 0.)
            bounds = [ink for _, _, ink in positioned_glyphs(text, font, spacing)]
    result = assess_dimensions(text, dimensions, capture_scale, min_height=min_height, min_width=min_width)
    if min_gap:
        gaps, required = assess_gaps(bounds, capture_scale, min_gap)
        result['gaps'] = gaps
        result['required_multiplier'] = max(result['required_multiplier'], required)
        result['minimum_met'] = result['required_multiplier'] <= 1. + 1e-7
    return result
