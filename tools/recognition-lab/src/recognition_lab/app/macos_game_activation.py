"""Identify and activate the macOS window containing the selected board."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class _Window:
    number: int
    pid: int
    bounds: tuple[float, float, float, float]


def _contains(bounds, point):
    x, y, width, height = bounds
    return x <= point[0] < x + width and y <= point[1] < y + height


def _intersects(a, b):
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


class MacGameActivation:
    def __init__(self, frame, grid, executor, *, quartz=None, appkit=None):
        if quartz is None:
            import Quartz as quartz
        if appkit is None:
            import AppKit as appkit
        self.quartz, self.appkit = quartz, appkit
        x_edges, y_edges = grid.accepted_geometry
        left, top = frame.mapping.to_desktop(x_edges[0], y_edges[0])
        right, bottom = frame.mapping.to_desktop(x_edges[-1], y_edges[-1])
        self.board = (left, top, right - left, bottom - top)
        self.points = tuple(executor.coordinates.values()) + ((left, top), (right, bottom))
        self.target = None

    def _windows(self):
        q = self.quartz
        rows = q.CGWindowListCopyWindowInfo(q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements,
                                            q.kCGNullWindowID)
        if rows is None:
            raise ValueError('Cannot inspect visible windows')
        windows = []
        for row in rows:
            try:
                if int(row[q.kCGWindowLayer]) != 0 or float(row.get(q.kCGWindowAlpha, 1)) <= 0:
                    continue
                pid = int(row[q.kCGWindowOwnerPID])
                if pid == os.getpid():
                    continue
                b = row[q.kCGWindowBounds]
                bounds = (float(b['X']), float(b['Y']), float(b['Width']), float(b['Height']))
                if bounds[2] <= 0 or bounds[3] <= 0:
                    continue
                windows.append(_Window(int(row[q.kCGWindowNumber]), pid, bounds))
            except (KeyError, TypeError, ValueError):
                continue
        return windows

    def _visible_target(self, windows):
        for index, window in enumerate(windows):
            # Board end edges may coincide with a window's outer edge.
            x, y, width, height = window.bounds
            left, top, board_width, board_height = self.board
            if not (x <= left and y <= top and left + board_width <= x + width and top + board_height <= y + height):
                continue
            if not all(_contains(window.bounds, point) for point in self.points[:-2]):
                continue
            if any(_intersects(other.bounds, self.board) for other in windows[:index]):
                raise ValueError('Another window obscures the selected board')
            return window
        raise ValueError('No visible game window contains the selected board and actions')

    def start(self):
        self.target = self._visible_target(self._windows())
        app = self.appkit.NSRunningApplication.runningApplicationWithProcessIdentifier_(self.target.pid)
        if app is None:
            raise ValueError('Game application is no longer running')
        current = self.appkit.NSRunningApplication.currentApplication()
        local_app = self.appkit.NSApplication.sharedApplication()
        yield_activation = getattr(local_app, 'yieldActivationToApplication_', None)
        activate_from = getattr(app, 'activateFromApplication_options_', None)
        if yield_activation is not None and activate_from is not None:
            yield_activation(app)
            requested = activate_from(current, 0)
        else:
            requested = app.activateWithOptions_(self.appkit.NSApplicationActivateIgnoringOtherApps)
        if not requested:
            raise ValueError('Game application refused activation')

    def confirmed(self):
        front = self.appkit.NSWorkspace.sharedWorkspace().frontmostApplication()
        if front is None or int(front.processIdentifier()) != self.target.pid:
            return False
        current = self._visible_target(self._windows())
        if current != self.target:
            raise ValueError('Game window moved, changed or is obscured after activation')
        return True
