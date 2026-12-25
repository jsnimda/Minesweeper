"""Per-paint cell annotations. Only text and font measurements survive a paint."""
from dataclasses import dataclass
from functools import lru_cache

import skia

from .label_appearance import (ADAPTIVE, BACKGROUND, DEFAULT_LABEL_APPEARANCE,
                               LABEL_BACKGROUND_COLOR, LABEL_BACKGROUND_PADDING_PX,
                               choose_adaptive_foreground, normalize_label_appearance)
from .rendering import label_typeface
from .selection import AnnotationHit
from .solver_symbols import MINE_FLAG, draw_symbol, symbol_supported

MIN_CELL_PIXELS = 12


@dataclass(frozen=True)
class Placement:
    kind: str
    text: str
    font: skia.Font | None
    x: float
    baseline: float
    bounds: tuple
    slot: tuple | None = None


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
    return Placement('state', text, font, x, baseline, tuple(ink), (0, 0, width, height))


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
            return Placement(kind, text, font, x, baseline, bounds, (0, top, width, bottom))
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


def _overlaps(bounds, others, gap):
    left, top, right, bottom = bounds
    for other in others:
        oleft, otop, oright, obottom = other
        if (left - gap < oright and right + gap > oleft
                and top - gap < obottom and bottom + gap > otop):
            return True
    return False


def _symbol_placement(kind, width, height, magnification, placements, *, background=False):
    if magnification <= 0 or width <= 0 or height <= 0:
        return None
    occupied = [item.bounds for item in placements]
    padding = LABEL_BACKGROUND_PADDING_PX / magnification if background else 0.0
    gap = max(0.5 / magnification, padding) + (padding if background else 0.0)
    base = min(width, height) * (0.42 if kind == MINE_FLAG else 0.36)
    margin = min(width, height) * 0.06
    sizes = []
    for factor in (1.0, .86, .72, .60, .50, .42, .34, .27, .20, .14):
        size = base * factor
        if size * magnification >= 1.5 or factor == .14:
            sizes.append(size)
    for size in sizes:
        if size <= 0 or size > min(width, height):
            continue
        positions = (
            ((width - size) / 2, (height - size) / 2),
            (margin, margin),
            (width - margin - size, margin),
            (margin, height - margin - size),
            (width - margin - size, height - margin - size),
            ((width - size) / 2, margin),
            ((width - size) / 2, height - margin - size),
            (margin, (height - size) / 2),
            (width - margin - size, (height - size) / 2),
        )
        for x, y in positions:
            x = max(0.0, min(width - size, x))
            y = max(0.0, min(height - size, y))
            bounds = (x, y, x + size, y + size)
            if not _overlaps(bounds, occupied, gap):
                return Placement('symbol', kind, None, x, y, bounds, (0, 0, width, height))
    return None


class CellLabels:
    """Collect eligible labels by exact source rectangle, independent of paint order."""
    def __init__(self, magnification, dpr, appearance=None, backdrop=None, *, label_appearance=None):
        self.magnification = magnification
        self.dpr = dpr
        if appearance is None:
            appearance = label_appearance
        self.appearance = (DEFAULT_LABEL_APPEARANCE if appearance is None
                           else normalize_label_appearance(appearance))
        self.backdrop = backdrop
        self.cells = {}
        self.probability_order = {}

    def record_fill(self, rect, color):
        if self.backdrop is not None and self.appearance == ADAPTIVE:
            self.backdrop.record_fill(rect, color)

    def add(self, rect, kind, text, *, opacity=1, hit=None, board_id=0):
        if text and round(255 * opacity):
            key = (board_id, (rect.left(), rect.top(), rect.right(), rect.bottom()))
            self.cells.setdefault(key, {})[kind] = (text, opacity, hit)
            if kind == 'probability':
                self.probability_order[key] = None

    def add_symbol(self, rect, kind, *, opacity=1, board_id=0):
        if kind and round(255 * opacity):
            key = (board_id, (rect.left(), rect.top(), rect.right(), rect.bottom()))
            self.cells.setdefault(key, {})['symbol'] = (kind, opacity, None)

    def _cell_placements(self, width, height, labels, items):
        placements = list(layout(width, height, self.magnification, self.dpr, labels))
        symbol = items.get('symbol')
        if symbol is None:
            return tuple(placements)
        code = symbol[0]
        placement = _symbol_placement(code, width, height, self.magnification, placements,
                                      background=self.appearance == BACKGROUND)
        if placement is not None:
            placements.append(placement)
            return tuple(placements)
        # Space is insufficient alongside text: omit the redundant probability
        # before dropping a certainty/flag symbol.
        if 'probability' in items:
            remaining = tuple((kind, text) for kind, text in labels if kind != 'probability')
            placements = list(layout(width, height, self.magnification, self.dpr, remaining))
            placement = _symbol_placement(code, width, height, self.magnification, placements,
                                          background=self.appearance == BACKGROUND)
            if placement is not None:
                placements.append(placement)
        return tuple(placements)

    def _ordered(self):
        # Only a painted probability promotes its cell above coincident grids.
        foreground = {}
        for key, items in self.cells.items():
            _, bounds = key
            left, top, right, bottom = bounds
            labels = tuple((kind, items[kind][0]) for kind in ('name', 'state', 'probability') if kind in items)
            placements = self._cell_placements(right - left, bottom - top, labels, items)
            if any(item.kind == 'probability' for item in placements):
                foreground[key] = (bounds, items, placements)
            elif placements:
                yield bounds, items, placements
        for key in self.probability_order:
            if key in foreground:
                yield foreground[key]

    def _paint_background(self, canvas, placement, left, top, right, bottom):
        if placement.kind not in ('name', 'probability') or self.appearance != BACKGROUND:
            return
        if self.magnification <= 0:
            return
        x0, y0, x1, y1 = placement.bounds
        pad = LABEL_BACKGROUND_PADDING_PX / self.magnification
        slot = placement.slot or (0, 0, right - left, bottom - top)
        bg_left = max(left, left + slot[0], left + x0 - pad)
        bg_top = max(top, top + slot[1], top + y0 - pad)
        bg_right = min(right, left + slot[2], left + x1 + pad)
        bg_bottom = min(bottom, top + slot[3], top + y1 + pad)
        if bg_right <= bg_left or bg_bottom <= bg_top:
            return
        rect = skia.Rect.MakeLTRB(bg_left, bg_top, bg_right, bg_bottom)
        clipped = hasattr(canvas, 'save') and hasattr(canvas, 'clipRect') and hasattr(canvas, 'restore')
        if clipped:
            canvas.save()
            canvas.clipRect(skia.Rect.MakeLTRB(left, top, right, bottom))
        canvas.drawRect(rect, skia.Paint(Color=LABEL_BACKGROUND_COLOR, AntiAlias=False))
        if clipped:
            canvas.restore()

    def draw(self, canvas):
        paint = skia.Paint(Color=skia.ColorWHITE, AntiAlias=True)
        for (left, top, right, bottom), items, placements in self._ordered():
            cell_rect = skia.Rect.MakeLTRB(left, top, right, bottom)
            # Only visible, selectable rows contribute to a cell target.
            target = None
            for placement in placements:
                if placement.kind == 'symbol':
                    code, opacity, _ = items['symbol']
                    if not symbol_supported(canvas, code):
                        continue
                    canvas.save()
                    canvas.clipRect(cell_rect)
                    draw_symbol(canvas, code, (left + placement.bounds[0], top + placement.bounds[1],
                                               left + placement.bounds[2], top + placement.bounds[3]),
                                opacity=opacity)
                    canvas.restore()
                    continue
                _, opacity, hit = items[placement.kind]
                x0, y0, x1, y1 = placement.bounds
                bounds = (left + x0, top + y0, left + x1, top + y1)
                self._paint_background(canvas, placement, left, top, right, bottom)
                if placement.kind == 'state' or self.appearance in ('plain', BACKGROUND):
                    color = skia.ColorWHITE
                elif self.appearance == ADAPTIVE and self.backdrop is not None:
                    background = self.backdrop.estimate(bounds, (left, top, right, bottom))
                    color = choose_adaptive_foreground(background, opacity)
                else:
                    color = skia.ColorWHITE
                paint.setColor(int(color))
                paint.setAlpha(round(255 * opacity))
                if placement.kind == 'state':
                    canvas.save()
                    canvas.clipRect(cell_rect)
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
