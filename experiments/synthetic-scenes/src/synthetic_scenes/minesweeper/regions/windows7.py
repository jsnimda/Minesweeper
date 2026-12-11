"""Windows 7 inspired glass frame and bottom controls."""
import math

import skia

from ..drawing import color, font_for
from ..numeric_appearance import container_insets, draw_container
from ..numeric_annotations import draw_numeric_text, measure_numeric_text
from ..numeric_typography import DEFAULT_NUMERIC_TYPOGRAPHY, make_numeric_font
from ..drawing import rect
from ..defaults import REGION_PADDING_SCALE, ZOOM
from ..geometry import scaled_measurement
from . import box, digit_slots
from .backgrounds import resolve_background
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


def _display_font_and_spacing(height, typography, *, min_ink_gap=0.):
    return make_numeric_font(DISPLAY_FONT, .70 * height, typography,
                             max_ink_height=height * (1 - 2 * (.055 + .033)), min_ink_gap=min_ink_gap)


def _display_width(height, slots, *, numeric_typography=None, min_ink_gap=0.):
    font, spacing = _display_font_and_spacing(height, numeric_typography, min_ink_gap=min_ink_gap)
    max_advance = max(measure_numeric_text(character, font)[0] for character in "0123456789-")
    if min_ink_gap or (numeric_typography is not None and numeric_typography != DEFAULT_NUMERIC_TYPOGRAPHY):
        # Reserve for overhanging glyphs, not just advances.
        for character in "0123456789-":
            advance, bounds = measure_numeric_text(character, font)
            max_advance = max(max_advance, max(advance, bounds.right()) - min(0, bounds.left()))
        max_advance += spacing + min_ink_gap
    return math.ceil(slots * max_advance + 2 * (.055 + .033 + .15) * height)


def _draw_display(canvas, bounds, value, theme, *, numeric_typography=None, numeric_appearance=None, min_ink_gap=0.):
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

    if numeric_appearance is None:
        rounded(0, radius, gradient_paint(_OUTER_COLORS, [0.0, .45, 1.0], y, bottom))
        rounded(outer_inset, max(0, radius - outer_inset),
                skia.Paint(Color=color(_INNER_COLORS[theme]), AntiAlias=True))
        inset = outer_inset + inner_inset
        rounded(inset, max(0, radius - inset),
                gradient_paint(_INTERIOR_COLORS[theme], [0.0, .55, 1.0], y + inset, bottom - inset))
    font, spacing = _display_font_and_spacing(height, numeric_typography, min_ink_gap=min_ink_gap)
    value_text = str(value)
    _, glyph_bounds = measure_numeric_text(value_text, font, spacing)
    text_x = (x + right) / 2 - (glyph_bounds.left() + glyph_bounds.right()) / 2
    baseline = (y + bottom) / 2 - (glyph_bounds.top() + glyph_bounds.bottom()) / 2
    return draw_numeric_text(
        canvas, value_text, value, bounds, text_x, baseline, font, "#FFFFFF" if numeric_appearance is None else numeric_appearance.foreground, spacing=spacing,
    )



_BACKGROUND_COLORS = {
    "blue": ("#D4DFE6", "#C2CFDB", "#B6C4D4"),
    "green": ("#D9E5D7", "#C8D8C5", "#B8CBB5"),
}
_FRAME_COLORS = {
    "blue": ("#BAC8D5", "#52677E", "#172C49"),
    "green": ("#C0CEC0", "#607760", "#263D2C"),
}


def _draw_background(canvas, width, height, theme, custom=None):
    key = "green" if theme == "green" else "blue"
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(0, 0), skia.Point(0, height)],
        [color(value) for value in (
            _BACKGROUND_COLORS[key] if custom is None else
            (custom["top"], custom["middle"], custom["bottom"]))],
        [0.0, .55, 1.0],
    )
    canvas.drawRect(skia.Rect.MakeWH(width, height), skia.Paint(Shader=shader))


def _draw_lighting(canvas, width, height, theme, custom=None):
    dark = "#46534F" if theme == "green" else "#465D78"
    if custom is not None:
        dark = custom["lighting"]
    stops = ((0.0, "#FFFFFF", .04), (.22, "#FFFFFF", .28),
             (.55, "#FFFFFF", 0.0), (.86, dark, .23), (1.0, "#FFFFFF", .08))
    colors = []
    for _, shade, opacity in stops:
        red, green, blue = bytes.fromhex(shade.lstrip("#"))
        colors.append(skia.ColorSetARGB(round(opacity * 255), red, green, blue))
    shader = skia.GradientShader.MakeLinear(
        [skia.Point(0, .10 * height), skia.Point(width, .30 * height)],
        colors, [position for position, _, _ in stops],
    )
    canvas.drawRect(skia.Rect.MakeWH(width, height), skia.Paint(Shader=shader))


def _draw_grid_frame(canvas, grid_origin, grid_size, zoom, theme, custom=None):
    gx, gy = grid_origin
    gw, gh = grid_size
    key = "green" if theme == "green" else "blue"
    shades = (_FRAME_COLORS[key] if custom is None else
              (custom["frame_outer"], custom["frame_middle"], custom["frame_inner"]))
    for inset, shade in zip((3, 2, 1), shades):
        inset = scaled_measurement(inset, zoom)
        rect(canvas, gx - inset, gy - inset, gw + 2 * inset, gh + 2 * inset, shade)


def layout(grid_size, cell_size, zoom=ZOOM, *, region_padding_scale=REGION_PADDING_SCALE, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0.):
    gw, gh = grid_size
    numeric_zoom = zoom * numeric_scale
    px, py = container_insets(numeric_appearance, zoom)
    s = UI_REFERENCE * numeric_zoom
    side_padding = scaled_measurement(16 * region_padding_scale, zoom)
    top_padding = scaled_measurement(16 * region_padding_scale, zoom)
    grid_gap = scaled_measurement(6, zoom)
    icon_gap = scaled_measurement(5, zoom)
    bottom_padding = scaled_measurement(8 * region_padding_scale, zoom)
    frame = scaled_measurement(3, zoom)
    h = max(scaled_measurement(18, numeric_zoom), round(1.12*s))
    slots = digit_slots(grid_size, cell_size)
    inset = scaled_measurement(2, numeric_zoom)
    display_height = h - 2 * inset
    cw = h + icon_gap + _display_width(display_height, slots, numeric_typography=numeric_typography, min_ink_gap=numeric_min_ink_gap) + 2 * px
    h += 2 * py
    minimum_width = 2 * side_padding + 2 * cw + grid_gap
    width = max(gw + 2 * (side_padding + frame), minimum_width)
    gx = (width - gw) // 2
    gy = top_padding + frame
    control_left = max(side_padding, gx - frame)
    control_right = width - control_left
    # A narrow grid cannot anchor both groups without overlap.
    if control_right - control_left < 2 * cw + grid_gap:
        control_left = side_padding
        control_right = width - side_padding
    cy = gy + gh + frame + grid_gap
    height = cy + h + bottom_padding
    return {
        **({"numeric_min_ink_gap": numeric_min_ink_gap} if numeric_min_ink_gap else {}),
        **({"numeric_zoom": numeric_zoom} if numeric_scale != 1.0 else {}),
        **({"numeric_appearance": numeric_appearance} if numeric_appearance is not None else {}),
        **({"numeric_typography": numeric_typography} if numeric_typography is not None else {}),
        "size": (width, height), "grid_origin": (gx, gy), "pad": side_padding,
        "zoom": zoom, "minimum_width": minimum_width, "icon_gap": icon_gap,
        "timer": box(control_left, cy, cw, h),
        "mine_counter": box(control_right - cw, cy, cw, h),
    }



def draw(canvas, layout, grid_size, theme, variant, status, remaining, elapsed, rows, columns, *, region_background=None):
    w,h = layout['size']
    gx,gy = layout['grid_origin']
    gw,gh = grid_size
    custom = (resolve_background("windows7", region_background)
              if region_background is not None else None)
    _draw_background(canvas, w, h, theme, custom)
    _draw_lighting(canvas, w, h, theme, custom)
    _draw_grid_frame(canvas, (gx, gy), (gw, gh), layout["zoom"], theme, custom)
    appearance = layout.get("numeric_appearance")
    displays = {}
    for kind, value in (('timer',elapsed),('mine_counter',remaining)):
        x,y,r,b = draw_container(canvas, layout[kind], appearance, layout["zoom"])
        icon_left = kind == 'timer'
        h0 = b-y
        dx1,dx2 = (x+h0+layout["icon_gap"],r) if icon_left else (x,r-h0-layout["icon_gap"])
        inset = scaled_measurement(2, layout.get('numeric_zoom', layout['zoom']))
        display = _draw_display(canvas, (dx1, y + inset, dx2, b - inset), value, theme,
                                numeric_typography=layout.get("numeric_typography"), numeric_appearance=appearance,
                                min_ink_gap=layout.get("numeric_min_ink_gap", 0.))
        # The detection component includes its icon, not just the display face.
        display["box"] = layout[kind]
        displays[kind] = display
        if icon_left:
            draw_control_icon(canvas, (x, y, x + h0, b), "clock")
        else:
            kind = "flower" if variant == "flower" else "mine"
            draw_control_icon(canvas, (r - h0, y, r, b), kind)
    return displays
