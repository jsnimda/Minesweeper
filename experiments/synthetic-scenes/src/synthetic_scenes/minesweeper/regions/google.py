"""Google game region with a centered green toolbar."""
import math

from ...color.hex import readable_foreground
from ..defaults import REGION_BACKGROUND_DEFAULTS, ZOOM

from ..drawing import color
from ..numeric_appearance import container_insets, draw_container
from ..geometry import scaled_measurement
from ..numeric_annotations import draw_numeric_text, measure_numeric_text
from ..numeric_typography import make_numeric_font
from . import box
from .google_controls import draw_icon


def _timer_text(elapsed):
    return str(min(999, max(0, int(elapsed))))


def layout(grid_size, cell_size, zoom=ZOOM, *, remaining=0, elapsed=0, region_padding_scale=None, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    gw, gh = grid_size
    numeric_zoom = zoom * numeric_scale
    px, py = container_insets(numeric_appearance, zoom)
    header = scaled_measurement(40, numeric_zoom)
    header += 2 * py
    padding = scaled_measurement(12, zoom)
    icon_size = scaled_measurement(28, numeric_zoom)
    icon_gap = scaled_measurement(6, zoom)
    group_gap = scaled_measurement(16, zoom)
    font, spacing = make_numeric_font("Arimo", 18 * numeric_zoom, numeric_typography,
                                      max_ink_height=icon_size, min_ink_gap=numeric_min_ink_gap)

    def text_width(value):
        advance, bounds = measure_numeric_text(str(value), font, spacing)
        return math.ceil(max(advance, bounds.width()))

    counter_text = text_width(remaining)
    timer_text = text_width(_timer_text(elapsed))
    counter_width = icon_size + icon_gap + counter_text + 2 * px
    timer_width = icon_size + icon_gap + timer_text + 2 * px
    group_width = counter_width + group_gap + timer_width
    minimum_width = group_width + 2 * padding
    width = max(gw, minimum_width)
    group_x = (width - group_width) // 2
    control_height = icon_size + 2 * py
    y = (header - control_height) // 2
    gx = (width - gw) // 2
    outer = 0 if region_padding_scale is None else scaled_measurement(12 * region_padding_scale, zoom)
    return {
        **({"numeric_min_ink_gap": numeric_min_ink_gap} if numeric_min_ink_gap else {}),
        **({"numeric_zoom": numeric_zoom} if numeric_scale != 1.0 else {}),
        **({"numeric_appearance": numeric_appearance} if numeric_appearance is not None else {}),
        **({"numeric_typography": numeric_typography} if numeric_typography is not None else {}),
        "size": (width + 2 * outer, header + gh + 2 * outer),
        "grid_origin": (gx + outer, header + outer),
        "header": header, "minimum_width": minimum_width, "zoom": zoom,
        "icon_size": icon_size, "icon_gap": icon_gap, "group_gap": group_gap,
        "mine_counter": box(group_x + outer, y + outer, counter_width, control_height),
        "timer": box(group_x + counter_width + group_gap + outer, y + outer, timer_width, control_height),
    }


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns, *, region_background=None):
    background = region_background if region_background is not None else REGION_BACKGROUND_DEFAULTS["google"]
    foreground = readable_foreground("#FFFFFF", background)
    canvas.clear(color(background))
    appearance = layout.get("numeric_appearance")
    if appearance is not None:
        foreground = appearance.foreground
    font, spacing = make_numeric_font("Arimo", 18 * layout.get("numeric_zoom", layout["zoom"]),
                                      layout.get("numeric_typography"), max_ink_height=layout["icon_size"], min_ink_gap=layout.get("numeric_min_ink_gap", 0.))
    icon_size = layout["icon_size"]
    gap = layout["icon_gap"]
    displays = {}
    for kind, value in (("mine_counter", str(remaining)), ("timer", _timer_text(elapsed))):
        x, y, right, bottom = draw_container(canvas, layout[kind], appearance, layout["zoom"])
        draw_icon(canvas, (x, y, x + icon_size, bottom),
                  "flag" if kind == "mine_counter" else "stopwatch")
        _, bounds = measure_numeric_text(value, font, spacing)
        text_x = x + icon_size + gap - bounds.left()
        baseline = (y + bottom - bounds.top() - bounds.bottom()) / 2
        displays[kind] = draw_numeric_text(
            canvas, value, remaining if kind == "mine_counter" else elapsed,
            layout[kind], text_x, baseline, font, foreground, spacing=spacing,
        )
    return displays
