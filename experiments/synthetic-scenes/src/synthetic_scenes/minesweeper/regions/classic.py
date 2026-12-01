"""Traditional raised frame, sunken header and LED counters."""
import math

from ..controls import _display_height, _display_text, _display_width, classic_bevel, digital, smiley
from ..drawing import color
from ..styles.classic import THEMES
from ..geometry import scaled_measurement
from . import box

UI_REFERENCE = 24


def layout(grid_size, cell_size, zoom=1.0, *, remaining=0, elapsed=0):
    gw, gh = grid_size
    s = UI_REFERENCE * zoom
    slots = len(_display_text(remaining))
    timer_slots = len(_display_text(elapsed))
    edge = max(scaled_measurement(2, zoom), round(.18*s))
    space = max(scaled_measurement(3, zoom), round(.28*s))
    original_height = max(scaled_measurement(16, zoom), round(1.05*s))
    h = _display_height(original_height)
    cw = math.ceil(_display_width(h, slots))
    timer_w = math.ceil(_display_width(h, timer_slots))
    reset_size = max(scaled_measurement(16, zoom), round(1.55*s))
    minimum_width = 2*max(cw, timer_w)+reset_size+4*space+2*edge
    width = max(gw+2*(edge+space), minimum_width)
    header_y = edge+space
    header_h = reset_size+2*space
    gy = header_y+header_h+space+edge
    height = gy+gh+space+edge
    cy = header_y+space+(reset_size-h)/2
    gx = (width-gw)//2
    return {'zoom': zoom, 'size': (width,height), 'grid_origin': (gx,gy), 'slots': slots, 'minimum_width': minimum_width,
            'edge': edge, 'header_box': box(edge,header_y-space//2,width-2*edge,header_h+space),
            'mine_counter': box(edge+space,cy,cw,h),
            'timer': box(width-edge-space-timer_w,cy,timer_w,h),
            'reset_button': box((width-reset_size)//2,header_y+space,reset_size,reset_size)}


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns):
    palette = THEMES[theme]
    w,h = layout['size']
    gx,gy = layout['grid_origin']
    gw,gh = grid_size
    edge = layout['edge']
    canvas.clear(color("#C0C0C0"))
    thickness = 3 * layout['zoom']
    classic_bevel(canvas, (0, 0, w, h), thickness, "#C0C0C0")
    classic_bevel(canvas, layout['header_box'], thickness, "#BDBDBD", sunken=True)
    classic_bevel(canvas, (gx-edge, gy-edge, gx+gw+edge, gy+gh+edge), thickness,
                  "#C0C0C0", sunken=True)
    digital(canvas, layout['mine_counter'], remaining, layout['slots'], palette, signed=True)
    digital(canvas, layout['timer'], elapsed, 3, palette)
    smiley(canvas, layout['reset_button'], status, palette, zoom=layout['zoom'])
