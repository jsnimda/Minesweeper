"""The current screenshot and its recognition state."""
from collections.abc import Callable
from dataclasses import replace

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

    def continue_frame(self, frame: Frame, *, before_replace: Callable[[], None] | None = None):
        """Continue the selected board when the caller guarantees visual compatibility.

        Geometry and predictions are carried forward, not measured on the new image.
        A pending update of the selected board has no publishable session and is rejected.
        """
        selection = self.selection
        previous = selection.cell_result
        if not self.can_continue_frame():
            raise ValueError('Select a grid with an initialized cell recognition session')
        if frame.image.size != self._frame.image.size:
            raise ValueError('Continuation requires identical screenshot dimensions')
        selected_cell = selection.selected_cell
        refresh_cells = selection.refresh_cells
        old_result = selection.snapshot.result
        grid = replace(previous.grid, detection_index=0, timings={}, diagnostics={})
        result = RecognitionResult(
            detections=[old_result.detections[previous.grid.detection_index]], grids=[grid],
            detection_provenance=old_result.detection_provenance,
            geometry_provenance=old_result.geometry_provenance, carried_geometry=True)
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
