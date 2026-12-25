"""Source-space highlights prepared once per selected solver object."""
from dataclasses import dataclass

import skia

from ..inspection.cell_inspection import selected_bounds
from ..inspection.component_names import variable_names
from .cell_labels import CellLabels
from .label_appearance import DEFAULT_LABEL_APPEARANCE
from .solver_visualization import probability_color, probability_label

PALETTE = (0xff388bfd, 0xffad64e8, 0xff00b6ba, 0xffea629c, 0xff83b52e, 0xffed8336)
CLUE_COLOR = 0xffffb000


@dataclass(frozen=True)
class ComponentOverlay:
    variables: tuple
    clues: tuple
    board_id: int = 0

    def draw(self, canvas, magnification, dpr, *, variables, clues, names, opacity, probability_labels=False, label_batch=None,
             probabilities=None, probability_colors=False, appearance=None, backdrop=None, label_appearance=None):
        if appearance is None:
            appearance = label_appearance
        owns_batch = label_batch is None
        batch = label_batch or CellLabels(magnification, dpr,
                                          DEFAULT_LABEL_APPEARANCE if appearance is None else appearance,
                                          backdrop)
        scale = dpr / magnification
        if variables or names or probability_labels or probability_colors:
            for rect, color, name in self.variables:
                if canvas.quickReject(rect):
                    continue
                if variables:
                    fill_color = (round(255 * opacity) << 24) | (color & 0xffffff)
                    fill = skia.Paint(Color=fill_color, AntiAlias=True)
                    canvas.drawRect(rect, fill)
                    batch.record_fill(rect, fill_color)
                    _outline(canvas, rect, color, scale)
                probability = probabilities.get(name) if probabilities else None
                if probability is not None:
                    if probability_colors:
                        probability_fill = probability_color(probability)
                        canvas.drawRect(rect, skia.Paint(Color=probability_fill, AntiAlias=True))
                        batch.record_fill(rect, probability_fill)
                    if probability_labels:
                        batch.add(rect, 'probability', probability_label(probability), board_id=self.board_id)
                if names and name and (not probability_labels or probabilities is not None or label_batch):
                    batch.add(rect, 'name', name, board_id=self.board_id)
        if owns_batch:
            batch.draw(canvas)
        if clues:
            for rect in self.clues:
                if not canvas.quickReject(rect):
                    _outline(canvas, rect, CLUE_COLOR, scale)


def _outline(canvas, rect, color, scale):
    width = min(2 * scale, rect.width() / 5, rect.height() / 5)
    stroke = skia.Paint(Color=color, AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=width)
    canvas.drawRect(rect.makeInset(width / 2, width / 2), stroke)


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
