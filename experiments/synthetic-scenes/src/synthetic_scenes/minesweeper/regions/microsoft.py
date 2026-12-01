"""Microsoft game region with a provisional right-side control panel."""
import math

from ..controls import icon_number
from ..drawing import circle, color, font_for, rect
from ..geometry import cell_gap, scaled_measurement
from . import box, digit_slots


def layout(grid_size, cell_size, zoom=1.0, *, tile_gap=None, remaining=0, elapsed=0):
    gw, gh = grid_size
    padding = scaled_measurement(16, zoom)
    sidebar_minimum = scaled_measurement(116, zoom)
    face_size = scaled_measurement(52, zoom)
    row_height = scaled_measurement(26, zoom)
    top_padding = scaled_measurement(20, zoom)
    face_gap = scaled_measurement(16, zoom)
    row_gap = scaled_measurement(8, zoom)
    bottom_padding = scaled_measurement(16, zoom)
    if tile_gap is None:
        tile_gap = cell_gap("microsoft", cell_size)
    slots = max(digit_slots(grid_size, cell_size, tile_gap), len(str(remaining)),
                len(str(min(999, max(0, elapsed)))))
    font = font_for("Arial", row_height * .57, True)
    max_advance = max(font.measureText(character) for character in "0123456789-")
    row_width = row_height + math.ceil(max_advance * slots)
    sidebar_width = max(sidebar_minimum, row_width + 2 * padding, face_size + 2 * padding)
    sidebar_height = top_padding + face_size + face_gap + 2 * row_height + row_gap + bottom_padding
    board_width = gw + 2 * padding
    height = max(gh + 2 * padding, sidebar_height)
    width = board_width + sidebar_width
    gx = padding
    gy = (height - gh) // 2
    face_x = board_width + (sidebar_width - face_size) // 2
    counter_y = top_padding + face_size + face_gap
    row_x = board_width + padding
    return {
        "size": (width, height), "grid_origin": (gx, gy), "zoom": zoom,
        "minimum_width": board_width + sidebar_width, "board_width": board_width,
        "sidebar_width": sidebar_width,
        "face_box": box(face_x, top_padding, face_size, face_size),
        "mine_counter": box(row_x, counter_y, row_width, row_height),
        "timer": box(row_x, counter_y + row_height + row_gap, row_width, row_height),
    }


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns):
    width, height = layout["size"]
    background = {"default": "#1b2934", "blue": "#222d42", "warm": "#332d28"}[theme]
    canvas.clear(color(background))
    rect(canvas, layout["board_width"], 0, layout["sidebar_width"], height, "#20212B")
    x, y, right, bottom = layout["face_box"]
    size = right - x
    cx, cy = (x + right) / 2, (y + bottom) / 2
    circle(canvas, cx, cy, size * .39, "#ffdf31")
    for direction in (-1, 1):
        circle(canvas, cx + direction * size * .13, cy - size * .10, size * .04, "#222222")
    # Provisional mouth and expression; refined in a later milestone.
    from ..drawing import line
    line(canvas, (cx - size * .16, cy + size * .13),
         (cx + size * .16, cy + size * .13), "#222222", size * .04)
    for kind, value in (("mine_counter", remaining), ("timer", elapsed)):
        icon_number(canvas, layout[kind], value, "timer" if kind == "timer" else "mine",
                    "microsoft", variant)
