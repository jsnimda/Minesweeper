"""Incremental desktop action execution with explicitly verified coordinates.

The caller schedules each step and supplies fresh observations. No desktop capture,
monitor enumeration, event loop, or timing policy is implemented here.
"""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class VerifiedPrimaryMapping:
    """Caller-attested primary monitor bounds in both Qt and mouse coordinates.

    ``coordinates_verified`` means the caller independently verified that Qt logical
    desktop coordinates and the mouse backend agree on this primary monitor. It must
    not be inferred from screenshot dimensions or from Qt's primary-screen status.
    """
    width: int
    height: int
    coordinates_verified: bool


@dataclass(frozen=True)
class Action:
    kind: str
    cell: tuple[int, int]


@dataclass(frozen=True)
class ExecutionReport:
    completed: tuple[Action, ...]
    skipped: tuple[Action, ...]
    failed: Action | None
    error: str | None
    cancelled: bool
    finished: bool
    may_have_changed: bool


def _coordinates(board, mapping, primary, cell):
    if (mapping is None or primary is None or primary.coordinates_verified is not True
            or type(primary.width) is not int or type(primary.height) is not int
            or primary.width <= 0 or primary.height <= 0):
        raise ValueError('A verified primary-monitor coordinate mapping is required')
    values = (mapping.origin_x, mapping.origin_y, mapping.logical_width, mapping.logical_height,
              mapping.pixel_width, mapping.pixel_height)
    if (not all(isfinite(v) for v in values) or mapping.logical_width <= 0 or mapping.logical_height <= 0
            or mapping.pixel_width <= 0 or mapping.pixel_height <= 0
            or mapping.origin_x < 0 or mapping.origin_y < 0
            or mapping.origin_x + mapping.logical_width > primary.width
            or mapping.origin_y + mapping.logical_height > primary.height):
        raise ValueError('Capture mapping is outside the verified primary monitor')
    if (not isinstance(cell, tuple) or len(cell) != 2
            or any(type(v) is not int for v in cell)):
        raise ValueError('Invalid cell coordinate')
    row, column = cell
    if not (0 <= row < board.rows and 0 <= column < board.columns and board.extraction_valid[row, column]):
        raise ValueError(f'Invalid extraction at {cell}')
    left, top, right, bottom = (float(v) for v in board.source_rectangles[row, column])
    if (not all(isfinite(v) for v in (left, top, right, bottom))
            or not (0 <= left < right <= mapping.pixel_width)
            or not (0 <= top < bottom <= mapping.pixel_height)):
        raise ValueError(f'Invalid source bounds at {cell}')
    x, y = mapping.to_desktop((left + right) / 2, (top + bottom) / 2)
    if not (0 <= x < primary.width and 0 <= y < primary.height):
        raise ValueError(f'Target outside primary monitor at {cell}')
    return x, y


class GameplayExecutor:
    """One-click-at-a-time executor, independent of Qt and the solver.

    ``verifier.verify_board()`` must conservatively compare a fresh live capture
    against the analyzed board before execution. ``verifier.cell_state(cell)``
    must observe the current cell after any necessary settling and return 'hidden',
    'flag', 'revealed', or an unrecognized value. The verifier must distinguish
    ordinary two-state flags from question marks and other unsupported states.
    Both methods must use fresh observations. Throughout execution the verifier
    must detect scene incompatibility and terminal-game conditions and raise on
    either, as well as on capture failure.
    The caller is responsible for hiding overlays and scheduling calls to ``step``.
    """
    def __init__(self, plan, board, mapping, primary, verifier, *, mouse=None):
        if verifier is None or not callable(getattr(verifier, 'verify_board', None)) or not callable(getattr(verifier, 'cell_state', None)):
            raise ValueError('A live-board verifier is required')
        self.actions = tuple(Action(kind, cell) for kind, cells in
                             (('unflag', plan.unflag), ('flag', plan.flag), ('reveal', plan.reveal))
                             for cell in cells)
        if any(len(set(cells)) != len(cells) for cells in (plan.unflag, plan.flag, plan.reveal)):
            raise ValueError('Duplicate actions are unsupported')
        if set(plan.unflag) & set(plan.flag) or set(plan.flag) & set(plan.reveal):
            raise ValueError('Conflicting actions are unsupported')
        self.coordinates = {action: _coordinates(board, mapping, primary, action.cell) for action in self.actions}
        # Validate the mapping even when there are no actions.
        if not self.actions:
            raise ValueError('No gameplay actions')
        self.verifier = verifier
        self.mouse = mouse
        self._index = 0
        self._verified = False
        self._completed = []
        self._skipped = []
        self._failed = None
        self._error = None
        self._cancelled = False
        self._may_have_changed = False
        self._revealed = False

    @property
    def report(self):
        return ExecutionReport(tuple(self._completed), tuple(self._skipped), self._failed, self._error,
                               self._cancelled, self._cancelled or self._error is not None or
                               self._index == len(self.actions), self._may_have_changed)

    def cancel(self):
        if not self.report.finished:
            self._cancelled = True
        return self.report

    def step(self):
        """Verify and execute at most one action; report any backend failure."""
        if self.report.finished:
            return self.report
        action = self.actions[self._index]
        try:
            if not self._verified:
                if self.verifier.verify_board() is not True:
                    raise ValueError('Live board does not match the analyzed capture')
                self._verified = True
            state = self.verifier.cell_state(action.cell)
            expected = 'flag' if action.kind == 'unflag' else 'hidden'
            if action.kind == 'reveal' and self._revealed and state == 'revealed':
                self._skipped.append(action)
                self._index += 1
                return self.report
            if state != expected:
                raise ValueError(f'Unexpected {state!r} state before {action.kind} at {action.cell}')
            if self.mouse is None:
                import pyautogui
                self.mouse = pyautogui
            x, y = self.coordinates[action]
            self._may_have_changed = True
            self.mouse.click(x=x, y=y, button='left' if action.kind == 'reveal' else 'right')
            after = self.verifier.cell_state(action.cell)
            wanted = {'unflag': 'hidden', 'flag': 'flag', 'reveal': 'revealed'}[action.kind]
            if after != wanted:
                raise ValueError(f'Unexpected {after!r} state after {action.kind} at {action.cell}; expected {wanted!r}')
            self._completed.append(action)
            self._revealed |= action.kind == 'reveal'
            self._index += 1
        except Exception as exc:
            self._failed = action
            self._error = f'{type(exc).__name__}: {exc}'
        return self.report
