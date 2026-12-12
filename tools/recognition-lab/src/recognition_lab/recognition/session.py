"""The current screenshot and its recognition state."""
from collections.abc import Callable

from ..capture.screen import Frame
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
