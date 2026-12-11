"""Annotations for the simple, unshaped numeric text drawn by game controls.

Boxes describe nominal drawing geometry, not thresholded raster pixels. Ink
bounds use tight outlines for custom typography and gap correction, and native
metric bounds for the legacy native path; they do not account for
capture filters, antialiasing fringes or later occlusion.
"""

import skia

from .drawing import color
from .numeric_typography import NumericFont, positioned_glyphs


def _outline_run(text, font, spacing):
    glyphs = list(positioned_glyphs(text, font, spacing))
    if not glyphs:
        return glyphs, 0., skia.Rect()
    inks = [g[2] for g in glyphs]
    bounds = skia.Rect.MakeLTRB(min(b[0] for b in inks), min(b[1] for b in inks),
                                max(b[2] for b in inks), max(b[3] for b in inks))
    return glyphs, glyphs[-1][0] + glyphs[-1][1], bounds


def measure_numeric_text(text, font, spacing=0.0):
    """Measure the same simple glyph run that will be drawn."""
    if isinstance(font, NumericFont):
        _, advance, bounds = _outline_run(text, font, spacing)
        return advance, bounds
    bounds = skia.Rect()
    if spacing == 0:
        return font.measureText(text, bounds=bounds), bounds
    x = 0.0
    extents = []
    for index, character in enumerate(text):
        glyph = skia.Rect()
        advance = font.measureText(character, bounds=glyph)
        if glyph.width() > 0 and glyph.height() > 0:
            extents.append((x + glyph.left(), glyph.top(), x + glyph.right(), glyph.bottom()))
        x += advance
        if index + 1 < len(text):
            x += spacing
    if extents:
        bounds = skia.Rect.MakeLTRB(min(b[0] for b in extents), min(b[1] for b in extents),
                                    max(b[2] for b in extents), max(b[3] for b in extents))
    return x, bounds


def draw_numeric_text(canvas, text, value, box, x, baseline, font, fill, *, spacing=0.0):
    """Draw a numeric text run and return its character geometry.

    Skia drawString uses simple glyph advances (not shaped or kerned runs).
    Zero spacing preserves the native full-string draw; explicit spacing draws
    the same glyphs individually at measured positions.
    Each slot spans its advance and the measured text run's vertical extent.
    Empty metric ink bounds are represented by None rather than invented ink.
    """
    paint = skia.Paint(Color=color(fill), AntiAlias=True)
    if isinstance(font, NumericFont):
        glyphs, _, run_bounds = _outline_run(text, font, spacing)
        characters = []
        for index, (character, (origin, advance, ink)) in enumerate(zip(text, glyphs, strict=True)):
            canvas.save()
            try:
                canvas.translate(x + origin, baseline)
                canvas.scale(font.sx, font.sy)
                canvas.drawString(character, 0, 0, font.font, paint)
            finally:
                canvas.restore()
            characters.append({
                "character": character, "index": index,
                "slot_box": (x + origin, baseline + run_bounds.top(), x + origin + advance, baseline + run_bounds.bottom()),
                "ink_box": (x + ink[0], baseline + ink[1], x + ink[2], baseline + ink[3]),
            })
        return {"text": text, "value": int(value), "box": box, "characters": characters}
    if spacing == 0:
        canvas.drawString(text, x, baseline, font, paint)
    _, run_bounds = measure_numeric_text(text, font, spacing)
    top = baseline + run_bounds.top()
    bottom = baseline + run_bounds.bottom()
    characters = []
    for index, character in enumerate(text):
        if spacing != 0:
            canvas.drawString(character, x, baseline, font, paint)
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
        x += advance + spacing
    return {
        "text": text,
        "value": int(value),
        "box": box,
        "characters": characters,
    }
