"""The current screenshot and its recognition state."""
from collections.abc import Callable
from dataclasses import replace
from math import isfinite

from ..capture.frame import Frame
from .results import RecognitionResult
from .state import RecognitionSelection


class RecognitionSession:
    def __init__(self):
        self._frame: Frame | None = None
        self._generation = 0
        self._selection = RecognitionSelection()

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

    def replace_frame(self, frame: Frame, *, before_replace: Callable[[], None] | None = None):
        # Invalidate pending work before hiding presentation of the old screenshot.
        self._generation += 1
        if before_replace is not None:
            before_replace()
        self._frame = frame
        self.selection.replace(None)

    def can_continue_frame(self):
        """Whether the selected grid has a current initialized cell session."""
        previous = self.selection.cell_result
        return (self._frame is not None and previous is not None
                and previous.incremental_session is not None
                and previous.incremental_session.loaded_model is self.selection._pipeline.cell)

    def refresh_frame(self, frame: Frame, *, before_replace: Callable[[], None] | None = None):
        """Reuse the selected accepted geometry, assuming the board stayed stationary.

        Matching capture metadata cannot establish that the board has not moved.
        Callers must establish that separately before using this path for gameplay.
        """
        self.validate_refresh_frame(frame)
        selection = self.selection
        grid = selection.grid()
        old_result = selection.snapshot.result
        selected_cell = selection.selected_cell
        carried_grid = replace(grid, detection_index=0, timings={}, diagnostics={})
        result = RecognitionResult(
            detections=[old_result.detections[grid.detection_index]], grids=[carried_grid],
            detection_provenance=old_result.detection_provenance,
            geometry_provenance=old_result.geometry_provenance, carried_geometry=True
        ).carry_geometry(old_result, grid, self._frame, frame).carry_detection(old_result, grid.detection_index)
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
        if old is None or old.capture is None or frame.capture is None or frame.capture != old.capture:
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

    def continue_frame(self, frame: Frame, *, before_replace: Callable[[], None] | None = None):
        """Continue the selected board when the caller guarantees visual compatibility.

        Geometry and predictions are carried forward, not measured on the new image.
        A pending update of the selected board has no publishable session and is rejected.
        """
        selection = self.selection
        previous = selection.cell_result
        if not self.can_continue_frame():
            raise ValueError('Select a grid with an initialized cell recognition session')
        if frame.size != self._frame.size:
            raise ValueError('Continuation requires identical screenshot dimensions')
        selected_cell = selection.selected_cell
        refresh_cells = selection.refresh_cells
        old_result = selection.snapshot.result
        grid = replace(previous.grid, detection_index=0, timings={}, diagnostics={})
        result = RecognitionResult(
            detections=[old_result.detections[previous.grid.detection_index]], grids=[grid],
            detection_provenance=old_result.detection_provenance,
            geometry_provenance=old_result.geometry_provenance, carried_geometry=True
        ).carry_geometry(old_result, previous.grid, self._frame, frame).carry_detection(old_result, previous.grid.detection_index)
        carried = replace(previous, source_image=frame.image, source_result=result, grid=grid,
                          execution_trace=None, carried_forward=True)
        self._generation += 1
        if before_replace is not None:
            before_replace()
        self._frame = frame
        selection.replace(result)
        identity = selection.snapshot.geometry_id(0)
        selection.select(identity)
        selection.publish_cell_result(identity, carried)
        selection.restore_refresh_cells(refresh_cells)
        if selected_cell is not None:
            selection.select_cell(*selected_cell)
