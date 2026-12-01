"""Windows 7 inspired glass frame and bottom controls."""
import math

import skia

from ..drawing import color, font_for, text
from ..drawing import gradient, rect
from ..geometry import scaled_measurement
from . import box, digit_slots
from .windows7_icons import draw_control_icon

UI_REFERENCE = 24
DISPLAY_FONT = "Arimo"
_OUTER_COLORS = ("#F8FBFF", "#D7E1EB", "#92A4B9")
_INTERIOR_COLORS = {
    "default": ("#234981", "#4267AA", "#5683C9"),
    "blue": ("#234981", "#4267AA", "#5683C9"),
    "green": ("#23532F", "#42784C", "#5C9867"),
}
_INNER_COLORS = {"default": "#263E65", "blue": "#263E65", "green": "#294B30"}


def _display_font(height):
    return font_for(DISPLAY_FONT, .70 * height, False)


def _display_width(height, slots):
    font = _display_font(height)
    max_advance = max(font.measureText(character) for character in "0123456789-")
    return math.ceil(slots * max_advance + 2 * (.055 + .033 + .15) * height)


def _draw_display(canvas, bounds, value, theme):
    x, y, right, bottom = bounds
    height = bottom - y
    radius = .13 * height
    outer_inset = .055 * height
    inner_inset = .033 * height

    def rounded(inset, corner_radius, paint):
        rect_bounds = skia.Rect.MakeLTRB(x + inset, y + inset, right - inset, bottom - inset)
        canvas.drawRoundRect(rect_bounds, corner_radius, corner_radius, paint)

    def gradient_paint(colors, stops, top, bottom_y):
        shader = skia.GradientShader.MakeLinear(
            [skia.Point(x, top), skia.Point(x, bottom_y)],
            [color(value) for value in colors], stops,
        )
        return skia.Paint(Shader=shader, AntiAlias=True)

    rounded(0, radius, gradient_paint(_OUTER_COLORS, [0.0, .45, 1.0], y, bottom))
    rounded(outer_inset, max(0, radius - outer_inset),
            skia.Paint(Color=color(_INNER_COLORS[theme]), AntiAlias=True))
    inset = outer_inset + inner_inset
    rounded(inset, max(0, radius - inset),
            gradient_paint(_INTERIOR_COLORS[theme], [0.0, .55, 1.0], y + inset, bottom - inset))
    text(canvas, str(value), (x + right) / 2, (y + bottom) / 2, _display_font(height), "#FFFFFF")



def layout(grid_size, cell_size, zoom=1.0):
    gw, gh = grid_size
    s = UI_REFERENCE * zoom
    pad = max(scaled_measurement(4, zoom), round(.5*s))
    h = max(scaled_measurement(18, zoom), round(1.12*s))
    gap = max(scaled_measurement(4, zoom), round(.25*s))
    slots = digit_slots(grid_size,cell_size)
    inset = scaled_measurement(2, zoom)
    display_height = h - 2 * inset
    cw = h + _display_width(display_height, slots)
    minimum_width = 2*cw+4*gap
    width = max(gw+2*pad, minimum_width)
    gx = (width-gw)//2
    gy = pad
    cy = gy+gh+gap
    height = cy+h+gap
    return {'size': (width,height), 'grid_origin': (gx,gy), 'pad': pad, 'zoom': zoom, 'minimum_width': minimum_width,
            'timer': box(gap,cy,cw,h), 'mine_counter': box(width-gap-cw,cy,cw,h)}


def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns):
    w,h = layout['size']
    gx,gy = layout['grid_origin']
    gw,gh = grid_size
    top, bottom, edge = (('#c8ecc4','#4a794c','#28542d') if theme == 'green'
                         else ('#d3efff','#4a6798','#263f6b'))
    gradient(canvas, 0,0,w,h,top,bottom)
    for inset, shade in ((3, edge), (2, '#d7ebf3'), (1, edge)):
        inset = scaled_measurement(inset, layout['zoom'])
        rect(canvas, gx-inset,gy-inset,gw+2*inset,gh+2*inset,shade)
    for kind, value in (('timer',elapsed),('mine_counter',remaining)):
        x,y,r,b = layout[kind]
        icon_left = kind == 'timer'
        h0 = b-y
        dx1,dx2 = (x+h0,r) if icon_left else (x,r-h0)
        inset = scaled_measurement(2, layout['zoom'])
        _draw_display(canvas, (dx1, y + inset, dx2, b - inset), value, theme)
        if icon_left:
            draw_control_icon(canvas, (x, y, x + h0, b), "clock")
        else:
            kind = "flower" if variant == "flower" else "mine"
            draw_control_icon(canvas, (r - h0, y, r, b), kind)
