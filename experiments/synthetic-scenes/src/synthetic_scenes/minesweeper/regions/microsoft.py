"""Microsoft game region with a provisional right-side control panel."""
import math

import skia

from ..drawing import color, rect
from ..geometry import cell_gap, scaled_measurement
from . import box
from .microsoft_face import draw_face
from .microsoft_controls import draw_row, format_timer, numeric_font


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
    icon_gap = scaled_measurement(7, zoom)
    font = numeric_font(zoom)
    # Reserve for any possible signed mine count on this board as well as
    # the actual values, so planning is stable before game generation.
    if tile_gap is None:
        tile_gap = cell_gap("microsoft", cell_size)
    columns = (gw + tile_gap) // (cell_size + tile_gap)
    rows = (gh + tile_gap) // (cell_size + tile_gap)
    cells = rows * columns
    values = (str(remaining), str(cells), str(-cells), format_timer(elapsed))
    widths = []
    for value in values:
        bounds = skia.Rect()
        advance = font.measureText(value, bounds=bounds)
        widths.append(max(advance, bounds.width()))
    row_width = row_height + icon_gap + math.ceil(max(widths))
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
        "sidebar_width": sidebar_width, "icon_gap": icon_gap,
        "face_box": box(face_x, top_padding, face_size, face_size),
        "mine_counter": box(row_x, counter_y, row_width, row_height),
        "timer": box(row_x, counter_y + row_height + row_gap, row_width, row_height),
    }


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns):
    width, height = layout["size"]
    background = {"default": "#1b2934", "blue": "#222d42", "warm": "#332d28"}[theme]
    canvas.clear(color(background))
    rect(canvas, layout["board_width"], 0, layout["sidebar_width"], height, "#20212B")
    draw_face(canvas, layout["face_box"], status)
    for kind, value in (("mine_counter", remaining), ("timer", elapsed)):
        draw_row(canvas, layout[kind], value, "timer" if kind == "timer" else "mine",
                 layout["zoom"], layout["icon_gap"])
