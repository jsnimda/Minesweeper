"""Traditional raised frame, sunken header and LED counters."""
import math

from ..controls import _display_text, _display_width, classic_bevel, digital, smiley
from ..drawing import color
from ..numeric_appearance import container_insets, draw_container
from ..seven_segment import DEFAULT_SEVEN_SEGMENT_GEOMETRY
from ..styles.classic import THEMES
from ..defaults import REGION_PADDING_SCALE, ZOOM
from ..geometry import scaled_measurement
from . import box
from .backgrounds import resolve_background

UI_REFERENCE = 24
_STRUCTURAL_BEVEL_THICKNESS = 4.5


def layout(grid_size, cell_size, zoom=ZOOM, *, remaining=0, elapsed=0, region_padding_scale=REGION_PADDING_SCALE, numeric_appearance=None, numeric_scale=1.0):
    gw, gh = grid_size
    numeric_zoom = zoom * numeric_scale
    slots = len(_display_text(remaining))
    timer_slots = len(_display_text(elapsed))
    frame = math.ceil(_STRUCTURAL_BEVEL_THICKNESS * zoom)
    grid_frame_thickness = _STRUCTURAL_BEVEL_THICKNESS * zoom
    # Reserve whole pixels without letting the fractional bevel eat into the padding.
    grid_frame_inset = math.ceil(grid_frame_thickness)
    padding = scaled_measurement(6 * region_padding_scale, zoom)
    panel_padding = scaled_measurement(3, zoom)
    separation = scaled_measurement(5, zoom)
    button_size = scaled_measurement(26, zoom)
    display_height = scaled_measurement(25, numeric_zoom)
    px, py = container_insets(numeric_appearance, zoom)
    geometry = (numeric_appearance.geometry if numeric_appearance is not None else None) or DEFAULT_SEVEN_SEGMENT_GEOMETRY
    counter_width = math.ceil(_display_width(display_height, slots, numeric_zoom, geometry=geometry)) + 2 * px
    timer_width = math.ceil(_display_width(display_height, timer_slots, numeric_zoom, geometry=geometry)) + 2 * px
    display_height += 2 * py
    panel_left = frame + padding
    inner_inset = frame + panel_padding
    minimum_panel_width = 2 * max(counter_width, timer_width) + button_size + 4 * inner_inset
    minimum_width = minimum_panel_width + 2 * panel_left
    width = max(gw + 2 * (panel_left + grid_frame_inset), minimum_width)
    panel_right = width - panel_left
    panel_top = panel_left
    control_height = max(button_size, display_height)
    panel_height = 2 * inner_inset + control_height
    panel_bottom = panel_top + panel_height
    grid_frame_top = panel_bottom + separation
    gy = grid_frame_top + grid_frame_inset
    height = gy + gh + panel_left + grid_frame_inset
    gx = (width - gw) // 2
    button_x = (width - button_size) // 2
    button_y = panel_top + inner_inset + (control_height - button_size) // 2
    display_y = panel_top + inner_inset + (control_height - display_height) // 2
    return {
        **({"numeric_zoom": numeric_zoom} if numeric_scale != 1.0 else {}),
        **({"numeric_appearance": numeric_appearance} if numeric_appearance is not None else {}),
        "zoom": zoom, "size": (width, height), "grid_origin": (gx, gy),
        "slots": slots, "minimum_width": minimum_width,
        "edge": frame, "header_box": (panel_left, panel_top, panel_right, panel_bottom),
        "grid_frame_thickness": grid_frame_thickness,
        "mine_counter": box(panel_left + inner_inset, display_y, counter_width, display_height),
        "timer": box(panel_right - inner_inset - timer_width, display_y, timer_width, display_height),
        "reset_button": box(button_x, button_y, button_size, button_size),
    }



def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns, *, region_background=None):
    palette = THEMES[theme]
    w,h = layout['size']
    gx,gy = layout['grid_origin']
    gw,gh = grid_size
    colors = (resolve_background("classic", region_background) if region_background is not None else
              {
                  "surface": "#C0C0C0",
                  "header": "#BDBDBD",
                  "highlight": "#FFFFFF",
                  "shadow": "#808080",
              })
    bevel_colors = {"highlight": colors["highlight"], "shadow": colors["shadow"]}
    canvas.clear(color(colors["surface"]))
    thickness = _STRUCTURAL_BEVEL_THICKNESS * layout['zoom']
    classic_bevel(canvas, (0, 0, w, h), thickness, colors["surface"], **bevel_colors)
    classic_bevel(canvas, layout['header_box'], thickness, colors["header"], sunken=True, **bevel_colors)
    # Keep the inner bevel edge flush with the pixel-aligned grid.
    grid_thickness = layout["grid_frame_thickness"]
    grid_frame = (gx - grid_thickness, gy - grid_thickness,
                  gx + gw + grid_thickness, gy + gh + grid_thickness)
    classic_bevel(canvas, grid_frame, grid_thickness, colors["surface"], sunken=True, **bevel_colors)
    appearance = layout.get("numeric_appearance")
    geometry = (appearance.geometry if appearance is not None else None) or DEFAULT_SEVEN_SEGMENT_GEOMETRY
    displays = {}
    for name, value, slots in (("mine_counter", remaining, layout["slots"]), ("timer", elapsed, 3)):
        inner = draw_container(canvas, layout[name], appearance, layout["zoom"])
        displays[name] = digital(canvas, inner, value, slots, palette, signed=name == "mine_counter",
                                 zoom=layout.get("numeric_zoom", layout["zoom"]), geometry=geometry, appearance=appearance)
        displays[name]["box"] = layout[name]
    smiley(canvas, layout['reset_button'], status, palette, zoom=layout['zoom'],
           surface=colors["surface"], **bevel_colors)
    return displays
