"""Microsoft game region with a right-side control panel."""
import math

import skia

from ..drawing import color, rect
from ..numeric_appearance import container_insets, draw_container
from ..defaults import REGION_PADDING_SCALE, ZOOM
from ..geometry import cell_gap, scaled_measurement
from . import box
from .backgrounds import resolve_background
from .microsoft_controls import draw_row, format_timer, numeric_font_and_spacing
from ..numeric_annotations import measure_numeric_text


def layout(grid_size, cell_size, zoom=ZOOM, *, tile_gap=None, remaining=0, elapsed=0, region_padding_scale=REGION_PADDING_SCALE, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    gw, gh = grid_size
    numeric_zoom = zoom * numeric_scale
    px, py = container_insets(numeric_appearance, zoom)
    padding = scaled_measurement(16, zoom)
    board_padding = scaled_measurement(16 * region_padding_scale, zoom)
    sidebar_minimum = scaled_measurement(116, zoom)
    row_height = scaled_measurement(26, numeric_zoom)
    top_padding = scaled_measurement(16, zoom)
    row_gap = scaled_measurement(6, zoom)
    bottom_padding = scaled_measurement(16, zoom)
    icon_gap = scaled_measurement(7, zoom)
    font, spacing = numeric_font_and_spacing(numeric_zoom, row_height, numeric_typography, min_ink_gap=numeric_min_ink_gap)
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
        advance, bounds = measure_numeric_text(value, font, spacing)
        widths.append(max(advance, bounds.width()))
    row_width = row_height + icon_gap + math.ceil(max(widths)) + 2 * px
    row_height += 2 * py
    sidebar_width = max(sidebar_minimum, row_width + 2 * padding)
    sidebar_height = top_padding + 2 * row_height + row_gap + bottom_padding
    board_width = gw + 2 * board_padding
    height = max(gh + 2 * board_padding, sidebar_height)
    width = board_width + sidebar_width
    gx = board_padding
    gy = (height - gh) // 2
    counter_y = top_padding
    row_x = board_width + padding
    return {
        **({"numeric_min_ink_gap": numeric_min_ink_gap} if numeric_min_ink_gap else {}),
        **({"numeric_zoom": numeric_zoom} if numeric_scale != 1.0 else {}),
        **({"numeric_appearance": numeric_appearance} if numeric_appearance is not None else {}),
        **({"numeric_typography": numeric_typography} if numeric_typography is not None else {}),
        "size": (width, height), "grid_origin": (gx, gy), "zoom": zoom,
        "minimum_width": board_width + sidebar_width, "board_width": board_width,
        "sidebar_width": sidebar_width, "icon_gap": icon_gap,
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
    appearance = layout.get("numeric_appearance")
    foreground = "#FFFFFF" if appearance is None else appearance.foreground
    displays = {}
    for kind, value in (("mine_counter", remaining), ("timer", elapsed)):
        displays[kind] = draw_row(
            canvas, draw_container(canvas, layout[kind], appearance, layout["zoom"]), value, "timer" if kind == "timer" else "mine",
            layout.get("numeric_zoom", layout["zoom"]), layout["icon_gap"], numeric_typography=layout.get("numeric_typography"), min_ink_gap=layout.get("numeric_min_ink_gap", 0.), foreground=foreground,
        )
        displays[kind]["box"] = layout[kind]
    return displays
