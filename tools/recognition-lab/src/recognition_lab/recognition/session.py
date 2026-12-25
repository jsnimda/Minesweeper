"""The current screenshot and its recognition state."""
from collections.abc import Callable
from dataclasses import replace
from math import isfinite

from ..capture.frame import Frame
from .mine_count import established_count
from .results import RecognitionResult
from .state import RecognitionSelection


class RecognitionSession:
    def __init__(self):
        self._frame: Frame | None = None
        self._generation = 0
        self._selection = RecognitionSelection(current_frame=lambda: self._frame)

    @property
    def selection(self) -> RecognitionSelection:
        return self._selection

    @property
    def frame(self) -> Frame | None:
        return self._frame

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def result(self) -> RecognitionResult | None:
        snapshot = self.selection.snapshot
        return snapshot.result if snapshot is not None else None

    def replace_frame(self, frame: Frame | None, *, before_replace: Callable[[], None] | None = None):
        # Invalidate pending work before hiding presentation of the old screenshot.
        self._generation += 1
        if before_replace is not None:
            before_replace()
        self._frame = frame
        self.selection.replace(None)

    def selected_mine_count(self):
        cell = self.selection.cell_result
        if cell is not None:
            return established_count(self.selection, self.frame, cell)
        return None

    def refresh_frame(self, frame: Frame, *, mine_count=None, before_replace: Callable[[], None] | None = None):
        """Reuse the selected accepted geometry, assuming the board stayed stationary.

        Matching capture metadata cannot establish that the board has not moved.
        Callers must establish that separately before using this path for gameplay.
        """
        self.validate_refresh_frame(frame)
        selection = self.selection
        grid = selection.grid()
        old_result = selection.snapshot.result
        selected_cell = selection.selected_cell
        count = mine_count or self.selected_mine_count()
        carried_grid = replace(grid, detection_index=0, timings={}, diagnostics={})
        result = RecognitionResult(
            detections=[old_result.detections[grid.detection_index]], grids=[carried_grid],
            detection_provenance=old_result.detection_provenance,
            geometry_provenance=old_result.geometry_provenance, carried_geometry=True
        )
        result.carry_geometry(old_result, grid, self._frame, frame, mine_count=count)
        result.carry_detection(old_result, grid.detection_index)
        self._generation += 1
        if before_replace is not None:
            before_replace()
        self._frame = frame
        selection.replace(result)
        selection.select(selection.snapshot.geometry_id(0))
        selection._pending_inspected_cell = selected_cell

    def validate_refresh_frame(self, frame: Frame):
        """Check whether a frame can reuse the selected geometry without changing state."""
        old = self._frame
        selection = self.selection
        grid = selection.grid()
        # Instance reuse has no effect on which source and region were captured.
        if (old is None or old.capture is None or frame.capture is None
                or replace(frame.capture, reuse_mss=old.capture.reuse_mss) != old.capture):
            raise ValueError('Refresh requires matching capture provenance')
        if frame.size != old.size:
            raise ValueError('Refresh requires identical screenshot dimensions')
        mapping = old.mapping
        if (mapping is None or frame.mapping != mapping
                or (mapping.pixel_width, mapping.pixel_height) != old.size
                or not all(isfinite(v) for v in (mapping.origin_x, mapping.origin_y,
                                                  mapping.logical_width, mapping.logical_height))
                or mapping.logical_width <= 0 or mapping.logical_height <= 0):
            raise ValueError('Refresh requires a valid, identical desktop mapping')
        if grid is None or grid.accepted_geometry is None:
            raise ValueError('Refresh requires selected accepted geometry')
        x_edges, y_edges = grid.accepted_geometry
        if (len(x_edges) < 2 or len(y_edges) < 2
                or not all(isfinite(v) for v in (*x_edges, *y_edges))
                or not (0 <= x_edges[0] < x_edges[-1] <= frame.size[0])
                or not (0 <= y_edges[0] < y_edges[-1] <= frame.size[1])
                or any(a >= b for a, b in zip(x_edges, x_edges[1:]))
                or any(a >= b for a, b in zip(y_edges, y_edges[1:]))):
            raise ValueError('Selected geometry is incompatible with the capture')
        old_result = selection.snapshot.result
        if not 0 <= grid.detection_index < len(old_result.detections):
            raise ValueError('Selected geometry has no matching detection')
