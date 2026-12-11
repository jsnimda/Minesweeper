"""Annotations for the simple, unshaped numeric text drawn by game controls.

Boxes describe nominal drawing geometry, not thresholded raster pixels. Ink
bounds use the actual drawing font's glyph metrics; they do not account for
capture filters, antialiasing fringes or later occlusion.
"""

import skia

from .drawing import color


def draw_numeric_text(canvas, text, value, box, x, baseline, font, fill):
    """Draw the original text run and return its character geometry.

    Skia drawString uses simple glyph advances (not shaped or kerned runs).
    Each slot spans its advance and the measured text run's vertical extent.
    Empty metric ink bounds are represented by None rather than invented ink.
    """
    canvas.drawString(text, x, baseline, font,
                      skia.Paint(Color=color(fill), AntiAlias=True))
    run_bounds = skia.Rect()
    font.measureText(text, bounds=run_bounds)
    top = baseline + run_bounds.top()
    bottom = baseline + run_bounds.bottom()
    characters = []
    for index, character in enumerate(text):
        bounds = skia.Rect()
        advance = font.measureText(character, bounds=bounds)
        ink_box = None
        if bounds.width() > 0 and bounds.height() > 0:
            ink_box = (
                x + bounds.left(), baseline + bounds.top(),
                x + bounds.right(), baseline + bounds.bottom(),
            )
        characters.append({
            "character": character,
            "index": index,
            "slot_box": (x, top, x + advance, bottom),
            "ink_box": ink_box,
        })
        x += advance
    return {
        "text": text,
        "value": int(value),
        "box": box,
        "characters": characters,
    }
