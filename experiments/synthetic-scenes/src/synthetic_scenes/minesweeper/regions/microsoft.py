"""Microsoft game region with a right-side control panel."""
import math

import skia

from ..drawing import color, rect
from ..defaults import REGION_PADDING_SCALE, ZOOM
from ..geometry import cell_gap, scaled_measurement
from . import box
from .backgrounds import resolve_background
from .microsoft_face import draw_face
from .microsoft_controls import draw_row, format_timer, numeric_font


def layout(grid_size, cell_size, zoom=ZOOM, *, tile_gap=None, remaining=0, elapsed=0, region_padding_scale=REGION_PADDING_SCALE):
    gw, gh = grid_size
    padding = scaled_measurement(16, zoom)
    board_padding = scaled_measurement(16 * region_padding_scale, zoom)
    sidebar_minimum = scaled_measurement(116, zoom)
    face_size = scaled_measurement(52, zoom)
    row_height = scaled_measurement(26, zoom)
    top_padding = scaled_measurement(16, zoom)
    face_gap = scaled_measurement(12, zoom)
    row_gap = scaled_measurement(6, zoom)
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
    board_width = gw + 2 * board_padding
    height = max(gh + 2 * board_padding, sidebar_height)
    width = board_width + sidebar_width
    gx = board_padding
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



def _draw_ambient(canvas, width, height, region_background=None):
    colors = (resolve_background("microsoft", region_background) if region_background is not None else
              {
                  "center": "#424B5C",
                  "edge": "#262A35",
              })
    shader = skia.GradientShader.MakeRadial(
        skia.Point(.30 * width, .20 * height), .90 * max(width, height),
        [color(colors["center"]), color(colors["edge"])], [0.0, 1.0],
    )
    canvas.drawRect(skia.Rect.MakeWH(width, height), skia.Paint(Shader=shader))


def _draw_sidebar(canvas, left, width, height, zoom):
    rect(canvas, left, 0, width, height, "#20212B")
    shadow_width = 8 * zoom
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(left, 0), skia.Point(left + shadow_width, 0)],
        [skia.ColorSetARGB(round(.22 * 255), 0, 0, 0), skia.ColorSetARGB(0, 0, 0, 0)],
        [0.0, 1.0],
    )
    canvas.save()
    try:
        canvas.clipRect(skia.Rect.MakeXYWH(left, 0, width, height))
        canvas.drawRect(skia.Rect.MakeXYWH(left, 0, min(width, shadow_width), height),
                        skia.Paint(Shader=shader))
    finally:
        canvas.restore()

def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns, *, grid=None, region_background=None):
    width, height = layout["size"]
    _draw_ambient(canvas, layout["board_width"], height, region_background)
    _draw_sidebar(canvas, layout["board_width"], layout["sidebar_width"], height, layout["zoom"])
    if grid is not None:
        canvas.drawImage(grid, *layout["grid_origin"])
    draw_face(canvas, layout["face_box"], status)
    for kind, value in (("mine_counter", remaining), ("timer", elapsed)):
        draw_row(canvas, layout[kind], value, "timer" if kind == "timer" else "mine",
                 layout["zoom"], layout["icon_gap"])
