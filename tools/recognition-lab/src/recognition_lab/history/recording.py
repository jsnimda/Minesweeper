"""Explicit independent-acquisition recording on the application GUI thread."""
from dataclasses import asdict
from pathlib import Path

from ..execution import InputContext
from .repository import HistoryRepository


class HistoryRecorder:
    """Track the current input context; never owns or changes live frame state."""
    def __init__(self, repository: HistoryRepository | None = None):
        self.repository = repository if repository is not None else HistoryRepository()
        self._current_id = None

    @property
    def current_context(self) -> InputContext | None:
        if self._current_id is None:
            return None
        try:
            context = self.repository.store.get(self._current_id)
        except KeyError:
            self._current_id = None
            return None
        if not isinstance(context, InputContext):
            self._current_id = None
            return None
        return context

    def invalidate(self) -> None:
        """Forget the live association when recording cannot be completed."""
        self._current_id = None

    def record_acquisition(self, frame, *, source_type: str, source_description: str) -> InputContext:
        """Record an already accepted independent input; invalidate on failure."""
        self._current_id = None
        metadata = {
            'source_description': source_description,
            'dimensions': frame.size,
            'frame_metadata': asdict(frame.metadata) if frame.metadata is not None else None,
            'desktop_mapping': asdict(frame.mapping) if frame.mapping is not None else None,
            'capture': None if frame.capture is None else {
                'backend': frame.capture.backend,
                'region': frame.capture.region,
                'high_resolution': frame.capture.high_resolution,
            },
        }
        context = self.repository.record_acquisition(source_type=source_type,
                    source_description=source_description, image=frame.image, metadata=metadata)
        self._current_id = context.id
        return context

    def record_file(self, frame, path) -> InputContext:
        return self.record_acquisition(frame, source_type='image file', source_description=Path(path).name)

    def record_capture(self, frame, *, region: bool) -> InputContext:
        description = 'Region capture' if region else 'Screen capture'
        return self.record_acquisition(frame, source_type='region capture' if region else 'screen capture',
                                       source_description=description)
