"""Source-space highlights prepared once per selected solver object."""
from dataclasses import dataclass

import skia

from ..inspection.cell_inspection import selected_bounds
from ..inspection.component_names import variable_names
from .cell_labels import CellLabels
from .rendering import label_typeface

PALETTE = (0xff388bfd, 0xffad64e8, 0xff00b6ba, 0xffea629c, 0xff83b52e, 0xffed8336)
CLUE_COLOR = 0xffffb000


@dataclass(frozen=True)
class ComponentOverlay:
    variables: tuple
    clues: tuple
    board_id: int = 0

    def draw(self, canvas, magnification, dpr, *, variables, clues, names, opacity, probability_labels=False, label_batch=None):
        batch = label_batch or CellLabels(magnification, dpr)
        scale = dpr / magnification
        if variables or names:
            for rect, color, name in self.variables:
                if canvas.quickReject(rect):
                    continue
                if variables:
                    fill = skia.Paint(Color=color, AntiAlias=True)
                    fill.setAlpha(round(255 * opacity))
                    canvas.drawRect(rect, fill)
                    _outline(canvas, rect, color, scale)
                if names and name:
                    if probability_labels and label_batch is None:
                        # The mathematical preview still uses its original standalone rendering.
                        if min(rect.width(), rect.height()) >= 24 * scale:
                            _preview_label(canvas, rect, name, scale)
                    else:
                        batch.add(rect, 'name', name, board_id=self.board_id)
        if label_batch is None:
            batch.draw(canvas)
        if clues:
            for rect in self.clues:
                if not canvas.quickReject(rect):
                    _outline(canvas, rect, CLUE_COLOR, scale)


def _outline(canvas, rect, color, scale):
    width = min(2 * scale, rect.width() / 5, rect.height() / 5)
    stroke = skia.Paint(Color=color, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=width)
    canvas.drawRect(rect.makeInset(width / 2, width / 2), stroke)


def _preview_label(canvas, rect, name, scale):
    size = 13 * scale
    font = skia.Font(label_typeface(), size)
    width = font.measureText(name)
    if width + 4 * scale > rect.width():
        return
    x = rect.centerX() - width / 2
    baseline = rect.centerY() + size * .35
    if min(rect.width(), rect.height()) >= 30 * scale:
        # Leave the center clear for the existing probability annotation.
        if rect.height() < 40 * scale:
            return
        baseline = rect.top() + 15 * scale
    background = skia.Rect.MakeLTRB(x - 2 * scale, baseline - size, x + width + 2 * scale, baseline + size * .25)
    canvas.drawRect(background, skia.Paint(Color=0xb8000000, AntiAlias=True))
    canvas.drawString(name, x, baseline, font, skia.Paint(Color=0xffffffff, AntiAlias=True))


def prepare_components(evidence, index):
    board = evidence.cell.board
    partition = evidence.analysis.partition
    variables = []
    clues = {}
    indices = range(len(partition)) if index is None else (index,)
    for i in indices:
        component = partition[i]
        color = PALETTE[i % len(PALETTE)]
        names = variable_names(component.variables) if index is not None else {}
        for cell in component.variables:
            bounds = selected_bounds(board, cell)
            if bounds is not None:
                variables.append((skia.Rect.MakeLTRB(*bounds), color, names.get(cell)))
        for constraint in component.constraints:
            bounds = selected_bounds(board, constraint.clue)
            if bounds is not None:
                clues[constraint.clue] = skia.Rect.MakeLTRB(*bounds)
    return ComponentOverlay(tuple(variables), tuple(clues.values()), id(board))
