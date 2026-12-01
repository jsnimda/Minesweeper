"""Google game region with a centered green toolbar."""
import math

import skia

from ..controls import clock
from ..drawing import color, font_for
from ..geometry import scaled_measurement
from ..symbols import draw_flag
from . import box


def _timer_text(elapsed):
    return str(min(999, max(0, int(elapsed))))


def layout(grid_size, cell_size, zoom=1.0, *, remaining=0, elapsed=0):
    gw, gh = grid_size
    header = scaled_measurement(40, zoom)
    padding = scaled_measurement(12, zoom)
    icon_size = scaled_measurement(28, zoom)
    icon_gap = scaled_measurement(6, zoom)
    group_gap = scaled_measurement(16, zoom)
    font = font_for("Arial", 18 * zoom, True)

    def text_width(value):
        bounds = skia.Rect()
        advance = font.measureText(str(value), bounds=bounds)
        return math.ceil(max(advance, bounds.width()))

    counter_text = text_width(remaining)
    timer_text = text_width(_timer_text(elapsed))
    counter_width = icon_size + icon_gap + counter_text
    timer_width = icon_size + icon_gap + timer_text
    group_width = counter_width + group_gap + timer_width
    minimum_width = group_width + 2 * padding
    width = max(gw, minimum_width)
    group_x = (width - group_width) // 2
    y = (header - icon_size) // 2
    gx = (width - gw) // 2
    return {
        "size": (width, header + gh), "grid_origin": (gx, header),
        "header": header, "minimum_width": minimum_width, "zoom": zoom,
        "icon_size": icon_size, "icon_gap": icon_gap, "group_gap": group_gap,
        "mine_counter": box(group_x, y, counter_width, icon_size),
        "timer": box(group_x + counter_width + group_gap, y, timer_width, icon_size),
    }


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns):
    canvas.clear(color("#4A752C"))
    font = font_for("Arial", 18 * layout["zoom"], True)
    icon_size = layout["icon_size"]
    gap = layout["icon_gap"]
    for kind, value in (("mine_counter", str(remaining)), ("timer", _timer_text(elapsed))):
        x, y, right, bottom = layout[kind]
        if kind == "mine_counter":
            draw_flag(canvas, x, y, icon_size, "google", fill="#F4511E")
        else:
            clock(canvas, x, y, icon_size, "#FBC02D", stopwatch=True)
        bounds = skia.Rect()
        font.measureText(value, bounds=bounds)
        text_x = x + icon_size + gap - bounds.left()
        baseline = (y + bottom - bounds.top() - bounds.bottom()) / 2
        canvas.drawString(value, text_x, baseline, font,
                          skia.Paint(Color=color("#FFFFFF"), AntiAlias=True))
