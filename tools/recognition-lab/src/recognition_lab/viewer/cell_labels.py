"""Per-paint cell annotations. Only text and font measurements survive a paint."""
from dataclasses import dataclass
from functools import lru_cache

import skia

from .rendering import label_typeface
from .selection import AnnotationHit

MIN_CELL_PIXELS = 12


@dataclass(frozen=True)
class Placement:
    kind: str
    text: str
    font: skia.Font
    x: float
    baseline: float
    bounds: tuple


@lru_cache(maxsize=4096)
def _measure(text, size, magnification):
    font = skia.Font(label_typeface(), size / magnification)
    ink = skia.Rect()
    advance = skia.Font(label_typeface(), size).measureText(text, bounds=ink)
    return font, min(0, ink.left()), max(advance, ink.right()), ink.top(), ink.bottom()


def _preferred_size(width, height, text, magnification):
    return min(height * .62, width * (.42 if len(text) > 1 else .65), 20 / magnification)


def _recognition(width, height, text, magnification, stacked):
    """HEAD's source-space font, advance, baseline and clipped ink rectangle."""
    size = _preferred_size(width, height, text, magnification)
    font = skia.Font(label_typeface(), size)
    ink = skia.Rect()
    advance = font.measureText(text, bounds=ink)
    x = (width - advance) / 2
    baseline = height / 2 + size * .36
    if stacked:
        # At high zoom, rounding ink to source pixels overstates the occupied space.
        skia.Font(label_typeface(), size * magnification).measureText(text, bounds=ink)
        ink = skia.Rect.MakeLTRB(*(edge / magnification for edge in ink))
    ink.offset(x, baseline)
    ink.intersect(skia.Rect.MakeWH(width, height))
    return Placement('state', text, font, x, baseline, tuple(ink))


def _fit(kind, text, width, height, top, bottom, magnification):
    """Fit a secondary label in physical pixels, retaining source-space positions."""
    available = (bottom - top) * magnification
    size = min(_preferred_size(width, height, text, magnification) * magnification, available * .62)
    # Below three physical pixels even the glyph body is barely distinguishable.
    while size >= 3:
        font, left, right, ink_top, ink_bottom = _measure(text, size, magnification)
        if right - left <= width * magnification and ink_bottom - ink_top <= available:
            x = (width - (left + right) / magnification) / 2
            baseline = (top + bottom) / 2 + size * .36 / magnification
            baseline = max(top - ink_top / magnification, min(baseline, bottom - ink_bottom / magnification))
            bounds = (max(0, x + left / magnification), max(top, baseline + ink_top / magnification),
                      min(width, x + right / magnification), min(bottom, baseline + ink_bottom / magnification))
            return Placement(kind, text, font, x, baseline, bounds)
        if size == 3:
            break
        size = max(3, size - .25)
    return None


@lru_cache(maxsize=2048)
def layout(width, height, magnification, dpr, labels):
    """Keep recognition fixed. Only secondary labels compete for remaining space."""
    if magnification <= 0 or dpr <= 0 or min(width, height) * magnification < MIN_CELL_PIXELS:
        return ()
    texts = dict(labels)
    state = _recognition(width, height, texts['state'], magnification, len(texts) > 1) if 'state' in texts else None
    name = texts.get('name')
    probability = texts.get('probability')
    if state:
        top, bottom = state.bounds[1], state.bounds[3]
    elif name and probability:
        top = bottom = height / 2
    else:
        top, bottom = height, 0
    above = _fit('name', name, width, height, 0, top, magnification) if name else None
    below = _fit('probability', probability, width, height, bottom, height, magnification) if probability else None
    if state and probability and not below:
        # Prefer the probability if only the upper region has room.
        alternate = _fit('probability', probability, width, height, 0, top, magnification)
        if alternate:
            return (alternate, state)
    if not state and name and probability and not (above and below):
        # Recenter the surviving label, preferring probability.
        below = _fit('probability', probability, width, height, 0, height, magnification)
        above = None if below else _fit('name', name, width, height, 0, height, magnification)
    if state and not (above or below) and len(texts) > 1:
        return layout(width, height, magnification, dpr, (('state', state.text),))
    return tuple(item for item in (above, state, below) if item is not None)


class CellLabels:
    """Collect eligible labels by exact source rectangle, independent of paint order."""
    def __init__(self, magnification, dpr):
        self.magnification = magnification
        self.dpr = dpr
        self.cells = {}
        self.probability_order = {}

    def add(self, rect, kind, text, *, opacity=1, hit=None, board_id=0):
        if text and round(255 * opacity):
            key = (board_id, (rect.left(), rect.top(), rect.right(), rect.bottom()))
            self.cells.setdefault(key, {})[kind] = (text, opacity, hit)
            if kind == 'probability':
                self.probability_order[key] = None

    def _ordered(self):
        # Only a painted probability promotes its cell above coincident grids.
        foreground = {}
        for key, items in self.cells.items():
            _, bounds = key
            left, top, right, bottom = bounds
            labels = tuple((key, items[key][0]) for key in ('name', 'state', 'probability') if key in items)
            placements = layout(right - left, bottom - top, self.magnification, self.dpr, labels)
            if any(item.kind == 'probability' for item in placements):
                foreground[key] = (bounds, items, placements)
            elif placements:
                yield bounds, items, placements
        for key in self.probability_order:
            if key in foreground:
                yield foreground[key]

    def draw(self, canvas):
        paint = skia.Paint(Color=skia.ColorWHITE, AntiAlias=True)
        for (left, top, right, bottom), items, placements in self._ordered():
            # Only visible, selectable rows contribute to a cell target.
            target = None
            for placement in placements:
                _, opacity, hit = items[placement.kind]
                x0, y0, x1, y1 = placement.bounds
                bounds = (left + x0, top + y0, left + x1, top + y1)
                paint.setAlpha(round(255 * opacity))
                if placement.kind == 'state':
                    canvas.save()
                    canvas.clipRect(skia.Rect.MakeLTRB(left, top, right, bottom))
                canvas.drawString(placement.text, left + placement.x, top + placement.baseline,
                                  placement.font, paint)
                if placement.kind == 'state':
                    canvas.restore()
                if hit is not None:
                    hits, identity, cell = hit
                    if target is not None:
                        # State and probability select the same cell. Include their gap,
                        # but exclude the noninteractive component name above them.
                        a, b, c, _ = target
                        bounds = (min(a, bounds[0]), b, max(c, bounds[2]), bounds[3])
                    target = bounds
            if target is not None:
                hits.append(AnnotationHit(target, identity, cell))
