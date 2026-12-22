"""Ordered batch execution with validated desktop coordinates."""
from contextlib import nullcontext
from dataclasses import dataclass, replace
from math import isfinite
from time import sleep


@dataclass(frozen=True)
class VerifiedPrimaryMapping:
    """Caller-attested primary monitor bounds in both Qt and mouse coordinates.

    ``coordinates_verified`` means the caller validated capture provenance, display
    geometry, scale and mouse dimensions against the current primary monitor.
    """
    width: int
    height: int
    coordinates_verified: bool


@dataclass(frozen=True)
class Action:
    kind: str
    cell: tuple[int, int]


@dataclass(frozen=True)
class ActionExecution:
    """The dispatched position is the argument to moveTo; buttons use the pointer.

    A button call can affect the game even when the backend raises.
    """
    index: int
    action: Action
    source_position: tuple[float, float]
    planned_desktop: tuple[float, float]
    dispatched_desktop: tuple[float, float] | None = None
    began: bool = False
    status: str = 'not_attempted'
    error: str | None = None
    may_have_changed: bool = False


@dataclass(frozen=True)
class ExecutionReport:
    completed: tuple[Action, ...]
    skipped: tuple[Action, ...]
    failed: Action | None
    error: str | None
    cancelled: bool
    finished: bool
    may_have_changed: bool
    actions: tuple[ActionExecution, ...] = ()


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
    return ((left + right) / 2, (top + bottom) / 2), (x, y)


def _release_after_failsafe(mouse, button):
    """Release only the held button at the current pointer position."""
    platform = mouse.platformModule
    # PyAutoGUI's X11 _mouseUp first moves the pointer; emit only its release event.
    if getattr(platform, '__name__', '').endswith('_pyautogui_x11'):
        platform.fake_input(platform._display, platform.X.ButtonRelease, platform.BUTTON_NAME_MAPPING[button])
        platform._display.sync()
    else:
        x, y = platform._position()
        platform._mouseUp(x, y, button)


class GameplayExecutor:
    """Execute the deduplicated plan in a single cancellable batch."""
    def __init__(self, plan, board, mapping, primary, *, mouse=None, hold_ms=0, pre_click_ms=0):
        unflag, reveal, flag = set(plan.unflag), set(plan.reveal), set(plan.flag)
        if flag & (unflag | reveal):
            raise ValueError('Conflicting actions are unsupported')
        self.actions = tuple(Action(kind, cell) for kind, cells in (
            ('unflag', sorted(unflag & reveal)), ('reveal', sorted(reveal)),
            ('flag', sorted(flag)), ('unflag', sorted(unflag - reveal)),
        ) for cell in cells)
        self.mapping = mapping
        self.planned = tuple(ActionExecution(index, action, *_coordinates(board, mapping, primary, action.cell))
                             for index, action in enumerate(self.actions))
        self.coordinates = {entry.action: entry.planned_desktop for entry in self.planned}
        self._action_reports = list(self.planned)
        if not self.actions:
            raise ValueError('No gameplay actions')
        if type(hold_ms) is not int or not 0 <= hold_ms <= 1000:
            raise ValueError('Mouse hold duration must be between 0 and 1000 ms')
        if type(pre_click_ms) is not int or not 0 <= pre_click_ms <= 1000:
            raise ValueError('Pre-click delay must be between 0 and 1000 ms')
        self.mouse = mouse
        self.hold_ms = hold_ms
        self.pre_click_ms = pre_click_ms
        self.measure_action = nullcontext
        self._completed = []
        self._failed = None
        self._error = None
        self._cancelled = False
        self._finished = False
        self._may_have_changed = False

    @property
    def report(self):
        return ExecutionReport(tuple(self._completed), (), self._failed, self._error,
                               self._cancelled, self._finished or self._cancelled or self._error is not None,
                               self._may_have_changed, tuple(self._action_reports))

    def cancel(self):
        if not self.report.finished:
            self._cancelled = True
        return self.report

    def execute(self):
        if self.report.finished:
            return self.report
        mouse = self.mouse
        if mouse is None:
            import pyautogui
            mouse = pyautogui
            self.mouse = mouse
        pause = getattr(mouse, 'PAUSE', None)
        try:
            if pause is not None:
                mouse.PAUSE = 0
            for index, action in enumerate(self.actions):
                if self._cancelled:
                    break
                entry = replace(self.planned[index], began=True)
                self._action_reports[index] = entry
                try:
                    x, y = self.coordinates[action]
                    kwargs = dict(button='left' if action.kind == 'reveal' else 'right')
                    if getattr(mouse, '__name__', None) == 'pyautogui':
                        kwargs['_pause'] = False
                    with self.measure_action():
                        move_kwargs = {'duration': 0}
                        if getattr(mouse, '__name__', None) == 'pyautogui':
                            move_kwargs['_pause'] = False
                        entry = replace(entry, dispatched_desktop=(x, y))
                        self._action_reports[index] = entry
                        mouse.moveTo(x, y, **move_kwargs)
                        if self.pre_click_ms:
                            sleep(self.pre_click_ms / 1000)
                        if self._cancelled:
                            self._action_reports[index] = replace(entry, status='cancelled')
                            break
                        self._may_have_changed = True
                        entry = replace(entry, may_have_changed=True)
                        if self.hold_ms:
                            pressed = False
                            try:
                                mouse.mouseDown(**kwargs)
                                pressed = True
                                sleep(self.hold_ms / 1000)
                            finally:
                                release_kwargs = kwargs
                                if getattr(mouse, '__name__', None) == 'pyautogui':
                                    release_kwargs = {'button': kwargs['button'], '_pause': False}
                                try:
                                    mouse.mouseUp(**release_kwargs)
                                except getattr(mouse, 'FailSafeException', ()):
                                    if pressed:
                                        _release_after_failsafe(mouse, kwargs['button'])
                                    raise
                        else:
                            mouse.click(**kwargs)
                    self._completed.append(action)
                    self._action_reports[index] = replace(entry, status='completed')
                except Exception as exc:
                    self._failed = action
                    self._error = f'{type(exc).__name__}: {exc}'
                    self._action_reports[index] = replace(entry, status='failed', error=self._error)
                    break
            self._finished = True
            return self.report
        finally:
            if pause is not None:
                mouse.PAUSE = pause
