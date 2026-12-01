"""Reusable procedural controls drawn directly on a Skia canvas."""
import skia

from .drawing import circle, color, font_for, line, mine, polygon, rect, text
from .symbols import draw_flag, draw_mine


def bevel(canvas, box, thickness, face, light, dark, sunken=False):
    x, y, r, b = box
    t = thickness
    if sunken:
        light, dark = dark, light
    rect(canvas, x, y, r-x, b-y, dark)
    polygon(canvas, [(x,y), (r,y), (r-t,y+t), (x+t,y+t),
                     (x+t,b-t), (x,b)], light)
    rect(canvas, x+t, y+t, r-x-2*t, b-y-2*t, face)


def classic_bevel(canvas, box, thickness, face, *, sunken=False, outline=0):
    """Draw a Classic UI bevel with an optional enclosing outline."""
    x, y, right, bottom = box
    if outline:
        rect(canvas, x, y, right - x, bottom - y, "#808080")
    x, y, right, bottom = x + outline, y + outline, right - outline, bottom - outline
    top_left, bottom_right = ("#808080", "#FFFFFF") if sunken else ("#FFFFFF", "#808080")
    t = thickness
    polygon(canvas, [(x, y), (right, y), (right - t, y + t),
                     (x + t, y + t), (x + t, bottom - t), (x, bottom)], top_left)
    polygon(canvas, [(right, y), (right, bottom), (x, bottom),
                     (x + t, bottom - t), (right - t, bottom - t),
                     (right - t, y + t)], bottom_right)
    rect(canvas, x + t, y + t, right - x - 2*t, bottom - y - 2*t, face)


_SEGMENT_ACTIVE = {
    "0": "012345", "1": "12", "2": "01643", "3": "01236",
    "4": "5612", "5": "05623", "6": "056432", "7": "012",
    "8": "0123456", "9": "012356", "-": "6",
}


def _display_text(value, slots=3):
    return str(value).zfill(max(3, slots))


def _display_height(unpadded_height):
    """Expand the original display height without changing its digits or border."""
    border = max(1, round(unpadded_height * .06))
    digit_height = unpadded_height - 2 * border
    return unpadded_height + 2 * .04 * digit_height


def _display_geometry(height, slots):
    """Return border, digit dimensions, padding and group width."""
    # Classic's original display height is integral. Recover it from the
    # padded height so its original recessed border thickness is preserved.
    unpadded_height = round(height / 1.0704)
    border = max(1, round(unpadded_height * .06))
    digit_height = (height - 2 * border) / 1.08
    digit_width = digit_height * .52
    padding = digit_height * .04
    group_width = digit_width * (slots + .23 * (slots - 1))
    return border, digit_height, digit_width, padding, group_width


def _display_width(height, slots):
    """Measure the bordered, padded display using the drawing geometry."""
    border, _, _, padding, group_width = _display_geometry(height, slots)
    return 2 * (border + padding) + group_width


def _digit_segments(x, y, width, height):
    """Seven non-overlapping polygons separated by a uniform diagonal gap."""
    thickness = .27 * width
    gap = .018 * height
    half_gap = gap / 2
    middle = y + height / 2
    right = x + width
    bottom = y + height
    # Offset diagonal joins by gap/sqrt(2), giving the same perpendicular
    # separation as the horizontal joins around the middle segment.
    diagonal = gap / 2 ** .5
    t = thickness
    return [
        [(x + diagonal, y), (right - diagonal, y),
         (right - t - diagonal, y + t), (x + t + diagonal, y + t)],
        [(right, y + diagonal), (right, middle - half_gap - diagonal),
         (right - t, middle - half_gap - t - diagonal),
         (right - t, y + t + diagonal)],
        [(right, middle + half_gap + diagonal), (right, bottom - diagonal),
         (right - t, bottom - t - diagonal),
         (right - t, middle + half_gap + t + diagonal)],
        [(x + t + diagonal, bottom - t), (right - t - diagonal, bottom - t),
         (right - diagonal, bottom), (x + diagonal, bottom)],
        [(x, middle + half_gap + diagonal), (x + t, middle + half_gap + t + diagonal),
         (x + t, bottom - t - diagonal), (x, bottom - diagonal)],
        [(x, y + diagonal), (x + t, y + t + diagonal),
         (x + t, middle - half_gap - t - diagonal), (x, middle - half_gap - diagonal)],
        [(x + diagonal, middle), (x + t + diagonal, middle - t + half_gap),
         (right - t - diagonal, middle - t + half_gap), (right - diagonal, middle),
         (right - t - diagonal, middle + t - half_gap), (x + t + diagonal, middle + t - half_gap)],
    ]


def _draw_digit(canvas, character, x, y, width, height):
    for number, points in enumerate(_digit_segments(x, y, width, height)):
        ink = "#FF0000" if str(number) in _SEGMENT_ACTIVE[character] else "#500000"
        polygon(canvas, points, ink)


def digital(canvas, box, value, slots, palette, signed=False):
    """Draw a zero-padded Classic display, with the sign in a digit slot."""
    x, y, r, b = box
    value_text = _display_text(value, slots)
    border, height, width, padding, group_width = _display_geometry(b - y, len(value_text))
    bevel(canvas, box, border, "#080000", palette[1], palette[2], sunken=True)
    group_left = x + ((r - x) - group_width) / 2
    for index, digit in enumerate(value_text):
        left = group_left + index * width * 1.23
        _draw_digit(canvas, digit, left, y + border + padding, width, height)


def _draw_smiley_face(canvas, cx, cy, diameter, status):
    """Draw the Classic face inside its outer, outlined circular bounds."""
    outline = .05 * diameter
    radius = (diameter - outline) / 2
    gradient_center = skia.Point(cx - .20 * diameter, cy - .25 * diameter)
    shader = skia.GradientShader.MakeRadial(
        gradient_center,
        .85 * diameter,
        [color("#FFFF65"), color("#FFE329"), color("#FF9870")],
        [0.0, .45, 1.0],
    )
    canvas.drawCircle(cx, cy, radius, skia.Paint(Shader=shader, AntiAlias=True))
    canvas.drawCircle(cx, cy, radius, skia.Paint(
        Color=color("#000000"), AntiAlias=True,
        Style=skia.Paint.kStroke_Style, StrokeWidth=outline,
    ))

    # The reference circle has an outer diameter of 2 * 37 + 4 = 78.
    scale = diameter / 78

    def face_point(x, y):
        return cx + (x - 60) * scale, cy + (y - 60) * scale

    if status == "won":
        lenses = (
            ((32, 43), (57, 43), (55, 58), (44, 64), (35, 56)),
            ((63, 43), (88, 43), (85, 56), (76, 64), (65, 58)),
        )
        lens_paint = skia.Paint(Color=color("#000000"), AntiAlias=True)
        for start, top, lower, control, end in lenses:
            lens = skia.Path()
            lens.moveTo(*face_point(*start))
            lens.lineTo(*face_point(*top))
            lens.lineTo(*face_point(*lower))
            lens.quadTo(*face_point(*control), *face_point(*end))
            lens.close()
            canvas.drawPath(lens, lens_paint)
        line(canvas, face_point(55, 47), face_point(65, 47), "#000000", 3 * scale)
    elif status == "lost":
        for left, right in ((42, 54), (66, 78)):
            line(canvas, face_point(left, 46), face_point(right, 58), "#000000", 4.5 * scale)
            line(canvas, face_point(right, 46), face_point(left, 58), "#000000", 4.5 * scale)
    else:
        eye_y = cy - .12 * diameter
        eye_spacing = .16 * diameter
        for direction in (-1, 1):
            circle(canvas, cx + direction * eye_spacing, eye_y, .085 * diameter, "#000000")

    mouth = skia.Path()
    end_y, control_y = (76, 61) if status == "lost" else (71, 86)
    mouth.moveTo(*face_point(45, end_y))
    mouth.quadTo(*face_point(60, control_y), *face_point(75, end_y))
    canvas.drawPath(mouth, skia.Paint(
        Color=color("#000000"), AntiAlias=True, Style=skia.Paint.kStroke_Style,
        StrokeWidth=5.5 * scale, StrokeCap=skia.Paint.kRound_Cap,
    ))


def smiley(canvas, box, status, palette, *, zoom=1.0):
    x, y, r, b = box
    size = min(r - x, b - y)
    classic_bevel(canvas, box, 2.5 * zoom, "#C0C0C0", outline=.8 * zoom)
    canvas.save()
    try:
        canvas.translate(x, y)
        _draw_smiley_face(canvas, (r - x) / 2, (b - y) / 2, .65 * size, status)
    finally:
        canvas.restore()


def clock(canvas, x, y, size, ink='#36536a', stopwatch=False):
    cx, cy = x+size/2, y+size*.53
    if stopwatch:
        rect(canvas, cx-.09*size, y+.04*size, .18*size, .10*size, ink)
        line(canvas, (cx+.22*size,y+.16*size), (cx+.30*size,y+.09*size), ink, .07*size)
    circle(canvas, cx, cy, .34*size, ink)
    circle(canvas, cx, cy, .25*size, '#fff4bd' if stopwatch else '#eef6fa')
    line(canvas, (cx,cy), (cx,cy-.17*size), ink, .045*size)
    line(canvas, (cx,cy), (cx+.12*size,cy+.06*size), ink, .045*size)


def icon_number(canvas, box, value, kind, style, variant='classic', ink='#ffffff', icon_side='left'):
    x, y, r, b = box
    h = b-y
    icon_x = x if icon_side == 'left' else r-h
    if kind == 'timer':
        clock(canvas, icon_x, y, h, '#f4c431' if style == 'google' else '#608ba5', style == 'google')
    elif style == 'google':
        draw_flag(canvas, icon_x, y, h, style)
    elif style == 'microsoft':
        mine(canvas, icon_x, y, h, fill='#c7dbe5')
    else:
        draw_mine(canvas, icon_x, y, h, style, variant)
    tx1, tx2 = (x+h, r) if icon_side == 'left' else (x, r-h)
    font = font_for('Arial', h*.57, True)
    text(canvas, str(value), (tx1+tx2)/2, (y+b)/2, font, ink)
