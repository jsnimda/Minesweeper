"""Rounded game region with soft, separate pill controls."""
import math

from ..defaults import REGION_BACKGROUND_DEFAULTS, ZOOM

from ..drawing import color, rounded_rect
from ..numeric_appearance import container_insets, draw_container
from ..defaults import REGION_PADDING_SCALE
from ..geometry import scaled_measurement
from ..numeric_annotations import draw_numeric_text, measure_numeric_text
from ..numeric_typography import make_numeric_font
from . import box
from .rounded_controls import draw_icon


def _timer_text(elapsed):
    minutes, seconds = divmod(max(0, int(elapsed)), 60)
    return f"{minutes}:{seconds:02d}"


def layout(grid_size, cell_size, zoom=ZOOM, *, tile_gap=None, remaining=0, elapsed=0, region_padding_scale=REGION_PADDING_SCALE, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    gw, gh = grid_size
    numeric_zoom = zoom * numeric_scale
    px, py = container_insets(numeric_appearance, zoom)
    padding = scaled_measurement(12 * region_padding_scale, zoom)
    pill_height = scaled_measurement(32, numeric_zoom) + 2 * py
    internal = scaled_measurement(10, zoom)
    icon_size = scaled_measurement(22, numeric_zoom)
    icon_gap = scaled_measurement(6, zoom)
    pill_gap = scaled_measurement(12, zoom)
    board_gap = scaled_measurement(10, zoom)
    font, spacing = make_numeric_font("Nunito", 18 * numeric_zoom, numeric_typography,
                                      max_ink_height=icon_size, min_ink_gap=numeric_min_ink_gap)

    def pill_width(value):
        advance, bounds = measure_numeric_text(value, font, spacing)
        return 2 * (internal + px) + icon_size + icon_gap + math.ceil(max(advance, bounds.width()))

    counter_width = pill_width(str(remaining))
    timer_width = pill_width(_timer_text(elapsed))
    content_width = max(gw, counter_width + pill_gap + timer_width)
    width = 2 * padding + content_width
    gy = padding + pill_height + board_gap
    gx = padding + (content_width - gw) // 2
    return {
        **({"numeric_min_ink_gap": numeric_min_ink_gap} if numeric_min_ink_gap else {}),
        **({"numeric_zoom": numeric_zoom} if numeric_scale != 1.0 else {}),
        **({"numeric_appearance": numeric_appearance} if numeric_appearance is not None else {}),
        **({"numeric_typography": numeric_typography} if numeric_typography is not None else {}),
        "size": (width, gy + gh + padding), "grid_origin": (gx, gy),
        "zoom": zoom, "minimum_width": 2 * padding + counter_width + pill_gap + timer_width,
        "padding": padding, "pill_height": pill_height, "icon_size": icon_size,
        "icon_gap": icon_gap, "internal_padding": internal,
        "mine_counter": box(padding, padding, counter_width, pill_height),
        "timer": box(width - padding - timer_width, padding, timer_width, pill_height),
    }


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns, *, region_background=None):
    canvas.clear(color(region_background if region_background is not None else REGION_BACKGROUND_DEFAULTS["rounded"]))
    font, spacing = make_numeric_font("Nunito", 18 * layout.get("numeric_zoom", layout["zoom"]),
                                      layout.get("numeric_typography"), max_ink_height=layout["icon_size"], min_ink_gap=layout.get("numeric_min_ink_gap", 0.))
    appearance = layout.get("numeric_appearance")
    foreground = "#40566B" if appearance is None else appearance.foreground
    displays = {}
    for name, value, icon in (("mine_counter", str(remaining), "flag"),
                              ("timer", _timer_text(elapsed), "clock")):
        x, y, right, bottom = draw_container(canvas, layout[name], appearance, layout["zoom"])
        height = bottom - y
        if appearance is None:
            rounded_rect(canvas, x, y, right - x, height, height / 2, "#FFFFFF")
        icon_x = x + layout["internal_padding"]
        icon_y = y + (height - layout["icon_size"]) // 2
        draw_icon(canvas, box(icon_x, icon_y, layout["icon_size"], layout["icon_size"]), icon)
        _, bounds = measure_numeric_text(value, font, spacing)
        text_x = icon_x + layout["icon_size"] + layout["icon_gap"] - bounds.left()
        baseline = (y + bottom - bounds.top() - bounds.bottom()) / 2
        displays[name] = draw_numeric_text(
            canvas, value, remaining if name == "mine_counter" else elapsed,
            layout[name], text_x, baseline, font, foreground, spacing=spacing,
        )
    return displays
