"""Viewer visualization of solver deductions and mine probabilities."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import skia

from cell_recognition.labels import VISIBLE_CLASSES
from minesweeper.solver.analysis import AnalysisMethod, AnalysisStatus, Consistency

from ..solver_probability import format_probability
from ..inspection.cell_inspection import selected_bounds
from .cell_labels import CellLabels
from .label_appearance import DEFAULT_LABEL_APPEARANCE
from .solver_symbols import (INCORRECT_FLAG, MINE_FLAG, UNVERIFIED_FLAG)
from ..recognition.state import ResultId


MINE_COLOR = 0x66dc2626
GUESS_COLOR = 0xffffff00
REVEAL_OUTLINE_COLOR = 0xff22c55e
SAFE_COLOR = 0x6622c55e  # Translucent green; independent of recognition overlay opacity.

_PROBABILITY_METHODS = (AnalysisMethod.LOCAL_PROBABILITY, AnalysisMethod.GLOBAL_PROBABILITY)
_UNCONSTRAINED_STOPS = ((0xB9, 0xE5, 0xFF), (0x43, 0x8E, 0xDB), (0x12, 0x3A, 0x91))


@dataclass(frozen=True)
class ProbabilityClassification:
    """Evidence-based presentation categories for solver probability cells."""
    safe: frozenset = frozenset()
    mines: frozenset = frozenset()
    constrained: frozenset = frozenset()
    unconstrained: frozenset = frozenset()
    unknown: frozenset = frozenset()


@dataclass(frozen=True)
class PreparedProbabilityCell:
    cell: tuple
    probability: object
    bounds: tuple
    state_name: str
    unconstrained: bool
    redundant_flag_mine: bool
    label: str
    warm_color: int
    blue_color: int


@dataclass(frozen=True)
class PreparedCertaintyCell:
    cell: tuple
    bounds: tuple
    color: int


@dataclass(frozen=True)
class PreparedDeductionCell:
    cell: tuple
    bounds: tuple
    color: int
    is_flag_mine: bool


@dataclass(frozen=True)
class PreparedSymbol:
    cell: tuple
    kind: str
    bounds: tuple


@dataclass(frozen=True)
class SolverPresentation:
    """Immutable per-result presentation data reused across paints."""
    probabilities: tuple
    classification: ProbabilityClassification
    recognized_flags: tuple = ()
    probability_entries: tuple | None = None
    certainty_entries: tuple | None = None
    deduction_entries: tuple | None = None
    symbol_entries: tuple | None = None


def _status_name(value):
    return getattr(value, 'value', value)


def classify_probability_cells(analysis):
    """Classify probability cells strictly from recorded solver evidence.

    Constrained cells are variables of completed counting stages. Unconstrained
    cells are published cells outside all original partition components, after
    excluding proven cells; global-weighting evidence must also be complete and
    count-consistent. Anything else remains unknown and keeps unified coloring.
    """
    status = getattr(analysis, 'status', None)
    consistency = getattr(analysis, 'consistency', None)
    if status == AnalysisStatus.CONTRADICTORY or consistency == Consistency.CONTRADICTORY:
        return ProbabilityClassification()

    probabilities = tuple(getattr(analysis, 'probabilities', None) or ())
    probability_cells = set()
    safe = set(getattr(analysis, 'safe', ()) or ())
    mines = set(getattr(analysis, 'mines', ()) or ())
    for cell, probability in probabilities:
        probability_cells.add(cell)
        if probability is None:
            continue
        if probability == 0:
            safe.add(cell)
        elif probability == 1:
            mines.add(cell)
        elif not 0 < probability < 1:
            # Invalid or unavailable probability evidence stays unclassified.
            continue
    conflicts = safe & mines
    safe -= conflicts
    mines -= conflicts
    proven = safe | mines

    unresolved_attr = getattr(analysis, 'unresolved', None)
    unresolved_cells = None if unresolved_attr is None else set(unresolved_attr)
    uncertain_probability_cells = probability_cells - proven - conflicts
    # Real BoardAnalysis records every originally unresolved cell in the
    # probability tuple (including None values). Missing or contradictory
    # unresolved membership is insufficient evidence for population categories.
    complete_unresolved_evidence = (
        unresolved_cells is not None and uncertain_probability_cells == unresolved_cells)

    partition = getattr(analysis, 'partition', None)
    method = getattr(analysis, 'method', None)
    if partition is None or not complete_unresolved_evidence:
        unknown = (probability_cells - proven) | (conflicts & probability_cells)
        return ProbabilityClassification(frozenset(safe), frozenset(mines),
                                         frozenset(), frozenset(), frozenset(unknown))

    component_vars = set()
    structural_conflicts = set(conflicts)
    for component in partition:
        for cell in getattr(component, 'variables', ()) or ():
            if cell in component_vars:
                structural_conflicts.add(cell)
            component_vars.add(cell)

    counted_complete = set()
    counted_by_partition = {}
    counted_any = set()
    for record in getattr(analysis, 'counting', ()) or ():
        variables = tuple(getattr(record, 'variables', ()) or ())
        index = getattr(record, 'partition_index', None)
        counted_any.update(variables)
        if type(index) is not int or not 0 <= index < len(partition):
            structural_conflicts.update(variables)
            continue
        if index in counted_by_partition:
            structural_conflicts.update(variables)
            structural_conflicts.update(counted_by_partition[index])
        else:
            counted_by_partition[index] = set(variables)
        allowed = set(getattr(partition[index], 'variables', ()) or ())
        for cell in variables:
            if cell not in allowed:
                structural_conflicts.add(cell)
        if _status_name(getattr(record, 'status', None)) == 'complete':
            counted_complete.update(variables)
        elif _status_name(getattr(record, 'status', None)) == 'contradictory':
            structural_conflicts.update(variables)

    # Counting variables outside their declared original component are ignored.
    counted_complete -= structural_conflicts
    counted_any -= structural_conflicts
    constrained = (counted_complete & component_vars) - proven - structural_conflicts

    # Only unresolved cells outside every original component can be
    # unconstrained. Original component variables excluded from counting remain
    # constrained/unknown and are never reclassified as unconstrained.
    outside_components = (uncertain_probability_cells - component_vars - counted_any
                          - structural_conflicts)
    if not outside_components <= unresolved_cells:
        outside_components = set()
    unconstrained = set()
    complete_evidence = (status != AnalysisStatus.BUDGET_EXHAUSTED
                         and consistency != Consistency.UNKNOWN)
    probability_values = dict(probabilities)
    if complete_evidence and method == AnalysisMethod.LOCAL_PROBABILITY:
        # Local probabilities never publish unconstrained values; a published
        # value outside all components is inconsistent retained evidence.
        if (getattr(analysis, 'global_weighting', None) is None
                and all(probability_values.get(cell) is None for cell in outside_components)):
            unconstrained = set(outside_components)
    elif complete_evidence and method == AnalysisMethod.GLOBAL_PROBABILITY:
        weighting = getattr(analysis, 'global_weighting', None)
        normalization = getattr(weighting, 'normalization', None)
        count = getattr(weighting, 'unconstrained_count', None)
        numerator = getattr(weighting, 'unconstrained_numerator', None)
        outside_proven = (proven - structural_conflicts) - component_vars - counted_any
        if (weighting is not None and normalization is not None and normalization > 0
                and type(count) is int and count >= 0
                and ((count == 0) == (numerator is None))
                and (len(outside_components) == count
                     or (not outside_components and count <= len(outside_proven)))):
            # All global unconstrained cells share one probability. If any
            # remain unresolved, every weighting-time unconstrained cell is in
            # outside_components; if none remain, they were all proven 0/1 by
            # global weighting and must be covered by proven cells outside the
            # original components.
            unconstrained = set(outside_components)

    unknown = (probability_cells - proven - constrained - unconstrained)
    unknown |= conflicts & probability_cells
    unknown |= structural_conflicts & probability_cells
    return ProbabilityClassification(frozenset(safe), frozenset(mines),
                                     frozenset(constrained), frozenset(unconstrained),
                                     frozenset(unknown))


def _recognized_flags(board):
    try:
        rows, columns = board.rows, board.columns
        valid = board.extraction_valid
        predictions = board.visible_predictions
        flag_id = VISIBLE_CLASSES.index('flag')
    except (AttributeError, IndexError, ValueError):
        return ()
    flags = []
    for row in range(rows):
        for column in range(columns):
            if valid[row, column] and int(predictions[row, column]) == flag_id:
                flags.append((row, column))
    return tuple(flags)


def _cell_sequence(value):
    try:
        return tuple(value)
    except TypeError:
        return id(value)


def solver_presentation_key(result):
    """Cheap invalidation key for a prepared presentation."""
    analysis = result.analysis
    try:
        board = result.request.recognition.board
    except AttributeError:
        board = None
    return (
        id(analysis),
        id(getattr(analysis, 'probabilities', None)),
        _cell_sequence(getattr(analysis, 'safe', ())),
        _cell_sequence(getattr(analysis, 'mines', ())),
        _cell_sequence(getattr(analysis, 'unresolved', ())),
        getattr(analysis, 'status', None),
        getattr(analysis, 'consistency', None),
        getattr(analysis, 'method', None),
        id(getattr(analysis, 'partition', None)),
        id(getattr(analysis, 'counting', None)),
        id(getattr(analysis, 'global_weighting', None)),
        id(board),
        id(getattr(board, 'visible_predictions', None)),
        id(getattr(board, 'extraction_valid', None)),
    )


def prepare_solver_presentation(result):
    analysis = result.analysis
    try:
        board = result.request.recognition.board
    except AttributeError:
        board = None
    probabilities = tuple(getattr(analysis, 'probabilities', None) or ())
    classification = classify_probability_cells(analysis)
    recognized_flags = _recognized_flags(board) if board is not None else ()
    probability_entries = []
    covered = set()
    if board is not None and analysis.method in _PROBABILITY_METHODS:
        for cell, probability in probabilities:
            state_name = _visible_uncertain_state(board, cell)
            if state_name is None:
                continue
            if probability is None:
                continue
            try:
                if not 0 <= probability <= 1:
                    continue
            except TypeError:
                continue
            bounds = selected_bounds(board, cell)
            if bounds is None:
                continue
            covered.add(cell)
            unconstrained = cell in classification.unconstrained
            redundant_flag_mine = state_name == 'flag' and (
                probability == 1 or cell in classification.mines)
            warm_color = probability_color(probability)
            blue_color = (unconstrained_probability_color(probability)
                          if unconstrained else warm_color)
            probability_entries.append(PreparedProbabilityCell(
                cell, probability, bounds, state_name, unconstrained,
                redundant_flag_mine, probability_label(probability), warm_color, blue_color))
        certainty_entries = []
        for cell, color in ((tuple((c, SAFE_COLOR) for c in sorted(classification.safe))
                             + tuple((c, MINE_COLOR) for c in sorted(classification.mines)))):
            if cell in covered:
                continue
            state = _visible_uncertain_state(board, cell)
            if state is None:
                continue
            if color == MINE_COLOR and state == 'flag':
                continue
            bounds = selected_bounds(board, cell)
            if bounds is not None:
                certainty_entries.append(PreparedCertaintyCell(cell, bounds, color))
        certainty_entries = tuple(certainty_entries)
        deduction_entries = ()
    else:
        certainty_entries = ()
        deduction_entries = []
        if board is not None and analysis.method not in _PROBABILITY_METHODS:
            for cell, color in ((tuple((c, SAFE_COLOR) for c in analysis.safe)
                                 + tuple((c, MINE_COLOR) for c in analysis.mines))):
                bounds = selected_bounds(board, cell)
                if bounds is None:
                    continue
                is_flag_mine = (color == MINE_COLOR
                                and _visible_uncertain_state(board, cell) == 'flag')
                deduction_entries.append(PreparedDeductionCell(
                    cell, bounds, color, is_flag_mine))
        deduction_entries = tuple(deduction_entries)
    symbol_entries = []
    if board is not None:
        for cell in classification.mines:
            state = _visible_uncertain_state(board, cell)
            if state == 'flag':
                continue
            if state is not None and state not in ('hidden', 'question_mark'):
                continue
            bounds = selected_bounds(board, cell)
            if bounds is not None:
                symbol_entries.append(PreparedSymbol(cell, MINE_FLAG, bounds))
        for cell in recognized_flags:
            if cell in classification.mines:
                continue
            symbol = INCORRECT_FLAG if cell in classification.safe else UNVERIFIED_FLAG
            bounds = selected_bounds(board, cell)
            if bounds is not None:
                symbol_entries.append(PreparedSymbol(cell, symbol, bounds))
    return SolverPresentation(probabilities, classification, recognized_flags,
                              tuple(probability_entries), tuple(certainty_entries),
                              tuple(deduction_entries), tuple(symbol_entries))


def visible_solver_results(controller):
    """Read noncontradictory analyses for source overlays."""
    return tuple(result for _, result in controller.results()
                 if result.analysis.status != AnalysisStatus.CONTRADICTORY
                 and result.analysis.consistency != Consistency.CONTRADICTORY)


def solver_overlay_description(result, *, separate_unconstrained_colors=True,
                               unconstrained_probabilities=True, next_action_outlines=True):
    """Describe currently enabled solver presentation layers accurately."""
    if result is None:
        return 'Solver overlay unavailable or off.'
    analysis = result.analysis
    if analysis.method in _PROBABILITY_METHODS:
        scope = 'Local' if analysis.method == AnalysisMethod.LOCAL_PROBABILITY else 'Global'
        if unconstrained_probabilities:
            risk = ('yellow-orange-red risk; blue unconstrained risk.'
                    if separate_unconstrained_colors
                    else 'yellow-orange-red risk.')
        else:
            risk = ('yellow-orange-red risk; unconstrained hidden.'
                    if separate_unconstrained_colors
                    else 'yellow-orange-red risk; unconstrained hidden.')
        message = (f'{scope} mine probability: green safe; {risk} '
                   'Red flag: proved mine; amber cross: unverified flag; red cross: safe flag. '
                   'Unknown cells uncolored.')
    else:
        message = ('Green safe; red mines; red flag proved mine; amber cross unverified flag; '
                   'red cross safe flag.')
    if next_action_outlines:
        message += ' Green/yellow outline: reveal/guess.'
    else:
        message += ' Outlines off.'
    message += ' Conditional on recognition.'
    if analysis.consistency == Consistency.UNKNOWN:
        message += ' Board consistency is unknown.'
    if analysis.status == AnalysisStatus.BUDGET_EXHAUSTED:
        message += ' Analysis is incomplete; retained proofs are shown.'
    return message


@lru_cache(maxsize=4096)
def probability_color(probability, *, unconstrained=False):
    """Green for exact zero; otherwise a yellow–orange–red risk gradient."""
    if unconstrained:
        return unconstrained_probability_color(probability)
    if probability == 0:
        return SAFE_COLOR
    if not 0 < probability <= 1:
        raise ValueError('probability must be between zero and one')
    p = float(probability)
    # Yellow (255, 235, 59), orange (255, 152, 0), red (220, 38, 38).
    start, end, t = ((255, 235, 59), (255, 152, 0), 2 * p) if p <= .5 else (
        (255, 152, 0), (220, 38, 38), 2 * p - 1)
    r, g, b = (round(a + (b - a) * t) for a, b in zip(start, end))
    return 0x66000000 | (r << 16) | (g << 8) | b


@lru_cache(maxsize=4096)
def unconstrained_probability_color(probability):
    """Blue piecewise gradient for uncertain unconstrained probabilities."""
    try:
        p = probability if isinstance(probability, Fraction) else Fraction(probability)
    except (TypeError, ValueError) as exc:
        raise ValueError('probability must be between zero and one') from exc
    if not 0 <= p <= 1:
        raise ValueError('probability must be between zero and one')
    half = Fraction(1, 2)
    if p <= half:
        start, end, t = _UNCONSTRAINED_STOPS[0], _UNCONSTRAINED_STOPS[1], p * 2
    else:
        start, end, t = _UNCONSTRAINED_STOPS[1], _UNCONSTRAINED_STOPS[2], (p - half) * 2
    r, g, b = (round(Fraction(a) + (b - a) * t) for a, b in zip(start, end))
    return 0x66000000 | (r << 16) | (g << 8) | b


blue_probability_color = unconstrained_probability_color


def probability_fill_color(probability, classification, cell, *, separate_unconstrained_colors=True):
    """Fill color honouring certainty precedence and the dual/unified preference."""
    if probability == 0:
        return SAFE_COLOR
    if probability == 1:
        return MINE_COLOR
    if (separate_unconstrained_colors and cell in classification.unconstrained
            and cell not in classification.safe and cell not in classification.mines):
        return unconstrained_probability_color(probability)
    return probability_color(probability)


@lru_cache(maxsize=4096)
def probability_label(probability):
    return format_probability(probability, decimals=0)


def _visible_uncertain_state(board, cell):
    """Return a recognised eligible cell state or None for unavailable geometry."""
    try:
        row, column = cell
        if not (0 <= row < board.rows and 0 <= column < board.columns):
            return None
        if not board.extraction_valid[row, column]:
            return None
        class_id = int(board.visible_predictions[row, column])
        if not 0 <= class_id < len(VISIBLE_CLASSES):
            return None
        name = VISIBLE_CLASSES[class_id]
        return name if name in ('hidden', 'flag', 'question_mark') else None
    except (AttributeError, IndexError, TypeError, ValueError):
        return None


def _add_solver_symbols(canvas, batch, board, classification, recognized_flags=()):
    """Queue mine and recognized-flag symbols once per paint, independent of labels."""
    # Proven mines: red flag only when the cell is not already recognized as a flag.
    for cell in classification.mines:
        state = _visible_uncertain_state(board, cell)
        if state == 'flag':
            continue
        if state is not None and state not in ('hidden', 'question_mark'):
            continue
        bounds = selected_bounds(board, cell)
        if bounds is not None:
            rect = skia.Rect.MakeLTRB(*bounds)
            if not (hasattr(canvas, 'quickReject') and canvas.quickReject(rect)):
                batch.add_symbol(rect, MINE_FLAG, board_id=id(board))
    # Recognized flags: red cross for proven safe, amber cross when uncertain,
    # and no redundant annotation for proven mines.
    for cell in recognized_flags:
        if cell in classification.mines:
            continue
        symbol = INCORRECT_FLAG if cell in classification.safe else UNVERIFIED_FLAG
        bounds = selected_bounds(board, cell)
        if bounds is not None:
            rect = skia.Rect.MakeLTRB(*bounds)
            if not (hasattr(canvas, 'quickReject') and canvas.quickReject(rect)):
                batch.add_symbol(rect, symbol, board_id=id(board))


def draw_solver_overlay(canvas, result, *, labels=False,
                        magnification=1, dpr=1, fills=True, guess_outline=False,
                        annotation_hits=None, label_batch=None, presentation=None,
                        appearance=None, backdrop=None,
                        separate_unconstrained_colors=True,
                        unconstrained_probabilities=True,
                        action_plan=None):
    """Draw one eligible result according to its actual solving method."""
    if presentation is None or presentation.probability_entries is None:
        presentation = prepare_solver_presentation(result)
    if label_batch is None:
        batch = CellLabels(magnification, dpr,
                           DEFAULT_LABEL_APPEARANCE if appearance is None else appearance,
                           backdrop)
        owns_batch = True
    else:
        batch = label_batch
        owns_batch = False
    classification = presentation.classification
    cell_identity = None
    if annotation_hits is not None:
        owner = result.request.identity
        cell_identity = ResultId(owner.snapshot, 'cell', owner.index)
    board = result.request.recognition.board
    analysis = result.analysis
    if (getattr(analysis, 'status', None) == AnalysisStatus.CONTRADICTORY
            or getattr(analysis, 'consistency', None) == Consistency.CONTRADICTORY):
        return
    probability_mode = analysis.method in _PROBABILITY_METHODS
    if probability_mode:
        if fills or labels:
            for entry in presentation.probability_entries:
                rect = skia.Rect.MakeLTRB(*entry.bounds)
                if hasattr(canvas, 'quickReject') and canvas.quickReject(rect):
                    continue
                if (fills and not entry.redundant_flag_mine
                        and not (entry.unconstrained and not unconstrained_probabilities)):
                    color = (entry.blue_color
                             if separate_unconstrained_colors and entry.unconstrained
                             else entry.warm_color)
                    canvas.drawRect(rect, skia.Paint(Color=color, AntiAlias=True))
                    batch.record_fill(rect, color)
                if (labels and not entry.redundant_flag_mine
                        and not (entry.unconstrained and not unconstrained_probabilities)):
                    hit = ((annotation_hits, cell_identity, entry.cell)
                           if cell_identity is not None else None)
                    batch.add(rect, 'probability', entry.label, hit=hit, board_id=id(board))
        if fills:
            for entry in presentation.certainty_entries:
                rect = skia.Rect.MakeLTRB(*entry.bounds)
                if hasattr(canvas, 'quickReject') and canvas.quickReject(rect):
                    continue
                canvas.drawRect(rect, skia.Paint(Color=entry.color, AntiAlias=True))
                batch.record_fill(rect, entry.color)
    elif fills:
        for entry in presentation.deduction_entries:
            if entry.is_flag_mine:
                continue
            rect = skia.Rect.MakeLTRB(*entry.bounds)
            if hasattr(canvas, 'quickReject') and canvas.quickReject(rect):
                continue
            canvas.drawRect(rect, skia.Paint(Color=entry.color, AntiAlias=True))
            batch.record_fill(rect, entry.color)
    if fills:
        for entry in presentation.symbol_entries:
            rect = skia.Rect.MakeLTRB(*entry.bounds)
            if hasattr(canvas, 'quickReject') and canvas.quickReject(rect):
                continue
            batch.add_symbol(rect, entry.kind, board_id=id(board))

    if action_plan is not None:
        draw_action_outlines(canvas, result, action_plan, magnification, dpr)
    if owns_batch:
        batch.draw(canvas)


def draw_action_outlines(canvas, result, plan, magnification, dpr):
    """Draw only the supplied actual gameplay plan; never derive a guess here."""
    if plan is None or magnification <= 0:
        return
    analysis = getattr(result, 'analysis', None)
    status = getattr(analysis, 'status', None)
    consistency = getattr(analysis, 'consistency', None)
    if (status == AnalysisStatus.CONTRADICTORY or consistency == Consistency.CONTRADICTORY
            or (status is not None and status not in (AnalysisStatus.COMPLETE,
                                                      AnalysisStatus.BUDGET_EXHAUSTED))):
        return
    board = result.request.recognition.board
    reveal = tuple(getattr(plan, 'reveal', ()) or ())
    if not reveal:
        return
    guess_probability = getattr(plan, 'guess_probability', None)
    if guess_probability is not None and (status != AnalysisStatus.COMPLETE
                                          or consistency != Consistency.CONSISTENT):
        return
    guess_cell = reveal[0] if guess_probability is not None and len(reveal) == 1 else None
    scale = 2 * dpr / magnification
    for cell in reveal:
        bounds = selected_bounds(board, cell)
        if bounds is None:
            continue
        color = GUESS_COLOR if cell == guess_cell else REVEAL_OUTLINE_COLOR
        paint = skia.Paint(Color=color, AntiAlias=True,
                           Style=skia.Paint.kStroke_Style, StrokeWidth=scale)
        canvas.drawRect(skia.Rect.MakeLTRB(*bounds), paint)


def draw_solver_guess(canvas, result, magnification, dpr, plan=None):
    """Compatibility wrapper: outlines require an explicit actual plan."""
    if plan is not None:
        draw_action_outlines(canvas, result, plan, magnification, dpr)
