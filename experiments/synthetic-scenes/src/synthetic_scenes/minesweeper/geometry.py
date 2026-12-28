"""Pure measurement functions shared by planning and rasterization."""
import math
import sys


from .defaults import CELL_SIZE, MICROSOFT_GAP_RATIO, REGION_PADDING_SCALE, ROUNDED_GAP_RATIO, STYLE, ZOOM
from .validation import validate_gap_ratios, validate_style

REGION_PADDING_SCALE_RANGE = (0.5, 2.0)


def drawing_scale(zoom, display_scale):
    # Underflow still represents a positive scale and reaches both drawing minima.
    return max(sys.float_info.min, zoom * display_scale)


def validate_zoom(zoom):
    """Accept only ordinary finite positive numbers, without coercing strings."""
    if type(zoom) not in (int, float):
        raise ValueError('zoom must be a positive finite number')
    try:
        valid = math.isfinite(zoom) and zoom > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError('zoom must be a positive finite number')
    return zoom


def validate_region_padding_scale(value):
    """Validate a dimensionless game-region outer-padding multiplier."""
    if type(value) not in (int, float):
        raise ValueError("region_padding_scale must be finite and between 0.5 and 2.0")
    try:
        valid = math.isfinite(value) and REGION_PADDING_SCALE_RANGE[0] <= value <= REGION_PADDING_SCALE_RANGE[1]
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError("region_padding_scale must be finite and between 0.5 and 2.0")
    return value


def scaled_measurement(value, zoom, minimum=1):
    """Round each measurement to nearest pixel (ties to even)."""
    return max(minimum, round(value * zoom))


def effective_cell_size(cell_size, zoom=ZOOM):
    validate_zoom(zoom)
    if type(cell_size) is not int or cell_size < 8:
        raise ValueError('cell_size must be an integer >= 8')
    return scaled_measurement(cell_size, zoom, minimum=8)


def cell_gap(style: str, cell_size: int, *, microsoft_gap_ratio: float = MICROSOFT_GAP_RATIO,
             rounded_gap_ratio: float = ROUNDED_GAP_RATIO) -> int:
    validate_style(style)
    validate_gap_ratios(microsoft_gap_ratio, rounded_gap_ratio)
    if style == 'microsoft':
        return max(1, round(cell_size * microsoft_gap_ratio))
    if style == 'rounded':
        return max(1, round(cell_size * rounded_gap_ratio))
    return 0


def measure_grid(rows, columns, style=STYLE, cell_size=CELL_SIZE, zoom=ZOOM, *,
                 microsoft_gap_ratio=MICROSOFT_GAP_RATIO, rounded_gap_ratio=ROUNDED_GAP_RATIO):
    cell_size = effective_cell_size(cell_size, zoom)
    if rows < 1 or columns < 1 or cell_size < 8:
        raise ValueError('Invalid grid dimensions or tile size')
    gap = cell_gap(style, cell_size, microsoft_gap_ratio=microsoft_gap_ratio,
                   rounded_gap_ratio=rounded_gap_ratio)
    pitch = cell_size + gap
    return columns * pitch - gap, rows * pitch - gap


def region_layout(grid_size, style, cell_size, zoom=ZOOM, *, tile_gap=None, remaining=0, elapsed=0,
                  region_padding_scale=None, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    """Return the exact panel dimensions and half-open control coordinates.

    numeric_min_ink_gap opts font-rendered controls into a native-pixel gap.
    Classic uses procedural spacing; dataset fitting checks its active ink gap.
    """
    validate_style(style)
    validate_zoom(zoom)
    if region_padding_scale is not None:
        validate_region_padding_scale(region_padding_scale)
    from .numeric_appearance import resolve_numeric_appearance
    numeric_appearance = resolve_numeric_appearance(numeric_appearance, style)
    from .numeric_legibility import validate_numeric_scale
    validate_numeric_scale(numeric_scale)
    numeric_options = {} if numeric_scale == 1.0 else {"numeric_scale": numeric_scale}
    if type(numeric_min_ink_gap) not in (int, float) or not math.isfinite(numeric_min_ink_gap) or numeric_min_ink_gap < 0:
        raise ValueError("numeric_min_ink_gap must be finite and nonnegative")
    if numeric_min_ink_gap and style != "classic":
        numeric_options["numeric_min_ink_gap"] = numeric_min_ink_gap
    if numeric_appearance is not None:
        if numeric_typography is not None:
            raise ValueError("Supply numeric_appearance or numeric_typography, not both")
        numeric_options["numeric_appearance"] = numeric_appearance
        numeric_typography = numeric_appearance.typography
    if numeric_typography is not None:
        from .numeric_typography import NumericTypography
        if not isinstance(numeric_typography, NumericTypography):
            raise TypeError("Expected NumericTypography")
        if style == "classic":
            raise ValueError("Classic uses seven-segment geometry, not numeric typography")
        numeric_options["numeric_typography"] = numeric_typography
    from .regions import STYLES
    # Tiny zooms retain usable controls and avoid zero-sized drawing primitives.
    effective_zoom = max(0.25, zoom)
    if style in ('google', 'flat'):
        return STYLES[style].layout(grid_size, cell_size, effective_zoom, remaining=remaining, elapsed=elapsed,
                                    region_padding_scale=region_padding_scale, **numeric_options)
    if region_padding_scale is None:
        region_padding_scale = REGION_PADDING_SCALE
    if style == 'classic':
        return STYLES[style].layout(grid_size, cell_size, effective_zoom, remaining=remaining, elapsed=elapsed,
                                    region_padding_scale=region_padding_scale, **numeric_options)
    if style in ('microsoft', 'rounded'):
        return STYLES[style].layout(grid_size, cell_size, effective_zoom, tile_gap=tile_gap,
                                    remaining=remaining, elapsed=elapsed,
                                    region_padding_scale=region_padding_scale, **numeric_options)
    return STYLES[style].layout(grid_size, cell_size, effective_zoom, region_padding_scale=region_padding_scale, **numeric_options)


def measure_game_region(rows, columns, style=STYLE, cell_size=CELL_SIZE, zoom=ZOOM, *,
                        microsoft_gap_ratio=MICROSOFT_GAP_RATIO, rounded_gap_ratio=ROUNDED_GAP_RATIO, remaining=0, elapsed=0,
                        region_padding_scale=None, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    effective = effective_cell_size(cell_size, zoom)
    grid_size = measure_grid(rows, columns, style, effective, microsoft_gap_ratio=microsoft_gap_ratio,
                             rounded_gap_ratio=rounded_gap_ratio)
    gap = cell_gap(style, effective, microsoft_gap_ratio=microsoft_gap_ratio,
                   rounded_gap_ratio=rounded_gap_ratio)
    return region_layout(grid_size, style, effective, zoom, tile_gap=gap, remaining=remaining, elapsed=elapsed,
                         region_padding_scale=region_padding_scale, numeric_typography=numeric_typography,
                         numeric_appearance=numeric_appearance, numeric_scale=numeric_scale, numeric_min_ink_gap=numeric_min_ink_gap)['size']



def displayed_elapsed(style, elapsed):
    elapsed = max(0, int(elapsed))
    return elapsed if style in ("classic", "microsoft", "flat", "rounded") else min(999, elapsed)


def numeric_render_window(layout, component, *, resize_factor=1., blur=0.):
    """A bounded native-pixel window around a control in the full logical panel.

    Keep the largest supported expanded crop (20% on each side), plus a
    conservative halo for rounded capture resizing and local blur. The board
    need not be rasterized. The window is clipped at the real panel boundary.
    """
    if component not in ('mine_counter', 'timer'):
        raise ValueError('Unknown numeric component')
    if not math.isfinite(resize_factor) or resize_factor <= 0 or not math.isfinite(blur) or blur < 0:
        raise ValueError('Invalid numeric capture geometry')
    x0, y0, x1, y1 = layout[component]
    width, height = layout['size']
    halo = math.ceil((4 + 3 * blur) / min(1., resize_factor)) + 2
    dx, dy = .2 * (x1 - x0) + halo, .2 * (y1 - y0) + halo
    return (max(0, math.floor(x0 - dx)), max(0, math.floor(y0 - dy)),
            min(width, math.ceil(x1 + dx)), min(height, math.ceil(y1 + dy)))


CROSS_CAP_EXTENSIONS = {"flat": 1 / math.sqrt(2), "round": 1, "square": math.sqrt(2)}


def validate_cross_minimum(minimum):
    if type(minimum) not in (float, int) or not 0 <= minimum <= 8:
        raise ValueError("Invalid minimum cross stroke width")


def validate_cross(span, thickness, cap, minimum):
    """Check the largest relative footprint, attained at the 8 px native minimum."""
    if any(type(value) not in (int, float) or not 0 < value <= 1 for value in (span, thickness)):
        raise ValueError("Cross span and thickness must be finite and in (0, 1]")
    validate_cross_minimum(minimum)
    if cap not in CROSS_CAP_EXTENSIONS:
        raise ValueError("Invalid cross cap")
    if span + CROSS_CAP_EXTENSIONS[cap] * max(thickness, minimum / 8) > 1:
        raise ValueError("Cross exceeds the cell")
