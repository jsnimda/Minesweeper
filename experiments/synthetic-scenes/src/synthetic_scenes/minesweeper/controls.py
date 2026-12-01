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


def smiley(canvas, box, status, palette):
    x, y, r, b = box
    s = min(r-x, b-y)
    bevel(canvas, box, max(1, round(s*.08)), *palette)
    cx, cy = (x+r)/2, (y+b)/2
    circle(canvas, cx, cy, .37*s, '#333333')
    circle(canvas, cx, cy, .33*s, '#ffdf31')
    for direction in (-1, 1):
        ex = cx+direction*.12*s
        if status == 'lost':
            for sign in (-1, 1):
                line(canvas, (ex-.045*s,cy-.10*s-sign*.04*s),
                     (ex+.045*s,cy-.10*s+sign*.04*s), '#222222', .035*s)
        else:
            circle(canvas, ex, cy-.10*s, .043*s, '#222222')
    if status == 'won':
        rect(canvas, cx-.25*s, cy-.15*s, .50*s, .11*s, '#222222')
    path = skia.Path()
    path.moveTo(cx-.16*s, cy+.12*s)
    path.quadTo(cx, cy+(-.04 if status == 'lost' else .27)*s, cx+.16*s, cy+.12*s)
    canvas.drawPath(path, skia.Paint(Color=color('#222222'), AntiAlias=True,
                    Style=skia.Paint.kStroke_Style, StrokeWidth=.04*s))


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
