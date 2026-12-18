"""Explicit independent-acquisition recording on the application GUI thread."""
from dataclasses import asdict
from pathlib import Path
from weakref import ref

import numpy as np

from ..execution import InputContext
from .repository import HistoryRepository


class HistoryRecorder:
    """Track the current input context; never owns or changes live frame state."""
    def __init__(self, repository: HistoryRepository | None = None):
        self.repository = repository if repository is not None else HistoryRepository()
        self._current_id = None
        self._frame_ref = None
        self._image_artifact_id = None
        self._resume_source = None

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
        self._frame_ref = None
        self._image_artifact_id = None

    def clear(self) -> None:
        """Clear retained history and permit a fresh baseline on the next workflow."""
        context = self.current_context
        source = ((context.source_type, context.source_description) if context is not None
                  else ('retained image', 'Retained live image'))
        self.repository.clear()
        self.invalidate()
        self._resume_source = source

    def context_for_workflow(self, frame):
        """Recreate only the input baseline after an explicit application clear."""
        context = self.current_context
        if context is None and self._resume_source is not None and frame is not None:
            source_type, description = self._resume_source
            context = self.record_acquisition(frame, source_type=source_type, source_description=description)
        return context

    def record_acquisition(self, frame, *, source_type: str, source_description: str) -> InputContext:
        """Record an already accepted independent input; invalidate on failure."""
        self.invalidate()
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
        self._resume_source = None
        self._current_id = context.id
        self._frame_ref = ref(frame)
        self._image_artifact_id = self.repository.store.initial_artifacts(context.id)[0].id
        return context

    def image_for_frame(self, frame):
        """Find or snapshot the actual frame within the current input context.

        A retained observation is reused only while the same frame still has
        identical pixels. A changed or replaced frame is a new observation, not
        a new input context. Baseline reconstruction is handled separately.
        """
        context = self.current_context
        if context is None:
            return None
        if self._frame_ref is not None and self._frame_ref() is frame and self._image_artifact_id is not None:
            try:
                prior = self.repository.payload(self._image_artifact_id)
                if np.array_equal(prior, frame.image):
                    return self.repository.store.get(self._image_artifact_id)
            except KeyError:
                pass
        artifact = self.repository.record_image_observation(context.id, frame.image)
        self._frame_ref = ref(frame)
        self._image_artifact_id = artifact.id
        return artifact

    def record_file(self, frame, path) -> InputContext:
        return self.record_acquisition(frame, source_type='image file', source_description=Path(path).name)

    def record_capture(self, frame, *, region: bool) -> InputContext:
        description = 'Region capture' if region else 'Screen capture'
        return self.record_acquisition(frame, source_type='region capture' if region else 'screen capture',
                                       source_description=description)
