"""Explicit independent-acquisition recording on the application GUI thread."""
from dataclasses import asdict
from pathlib import Path
from weakref import WeakKeyDictionary

from ..execution import InputContext, Lifecycle, Outcome
from .repository import HistoryRepository
from .trace_timing import occurrence_from_trace_span


class HistoryRecorder:
    """Track the current input context; never owns or changes live frame state."""
    def __init__(self, repository: HistoryRepository | None = None):
        self.repository = repository if repository is not None else HistoryRepository()
        self._current_id = None
        self._sources = WeakKeyDictionary()
        self._image_artifact_id = None
        self._resume_source = None
        self._solver_artifacts = WeakKeyDictionary()
        self.acquisition_execution_id = None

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
        self._sources.clear()
        self._image_artifact_id = None
        self._solver_artifacts.clear()
        self.acquisition_execution_id = None

    def clear(self) -> None:
        """Clear retained history and permit a fresh baseline on the next workflow."""
        context = self.current_context
        source = ((context.source_type, context.source_description) if context is not None
                  else ('retained image', 'Retained live image'))
        self.repository.clear()
        self.invalidate()
        self._resume_source = source

    def defer_restored_input(self):
        """Let the first workflow retain the restored frame as a producerless input."""
        self._resume_source = ('retained image', 'Restored Run All image')

    def context_for_workflow(self, frame):
        """Create an input baseline when a workflow first uses retained Live evidence."""
        context = self.current_context
        if context is None and self._resume_source is not None and frame is not None:
            source_type, description = self._resume_source
            # A continuation may have replaced the Live acquisition while its
            # old context still described the original file or screen capture.
            if frame.capture is not None:
                region = frame.capture.region is not None
                source_type = 'region capture' if region else 'screen capture'
                description = 'Region capture' if region else 'Screen capture'
            elif frame.metadata is not None and frame.metadata.file_path is not None:
                source_type, description = 'image file', Path(frame.metadata.file_path).name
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
                'reuse_mss': frame.capture.reuse_mss,
            },
        }
        context = self.repository.record_source_acquisition(source_type=source_type,
                    source_description=source_description, source=frame, metadata=metadata)
        self._resume_source = None
        self._current_id = context.id
        self._image_artifact_id = self.repository.store.initial_artifacts(context.id)[0].id
        self._sources[frame] = self._image_artifact_id
        return context

    def record_solver(self, result, context_id, board, cell_id, *, producer_id=None):
        artifact = self.repository.record_solver(
            context_id, result.evidence, board.id, cell_id, producer_id=producer_id,
            duration_ms=result.duration_ms)
        self._solver_artifacts.setdefault(result.evidence, {})[context_id, cell_id] = (board.id, artifact.id)
        return artifact

    def solver_artifacts(self, result, context_id, cell_id):
        repo = self.repository
        ids = self._solver_artifacts.get(result.evidence, {}).get((context_id, cell_id), ())
        if ids and all(repo.has_payload(identity) for identity in ids):
            sources = repo.cell_sources(cell_id)
            if (sources is not None
                    and all(repo.has_payload(identity) for identity in sources if identity is not None)
                    and repo.payload(cell_id) is result.evidence.cell
                    and repo.payload(ids[0]) is result.evidence.logical_board
                    and repo.payload(ids[1]) is result.evidence
                    and repo.solver_sources(ids[1]) == (ids[0], cell_id)):
                return ids
        return ()

    def associate_observation(self, frame, artifact):
        if self.current_context is not None and artifact.input_context_id == self.current_context.id:
            self._sources[frame] = artifact.id

    def image_for_frame(self, frame):
        """Find or retain this acquisition within the current input context."""
        context = self.current_context
        if context is None:
            return None
        artifact_id = self._sources.get(frame)
        if artifact_id is not None and self.repository.has_payload(artifact_id):
            return self.repository.store.get(artifact_id)
        artifact = self.repository.record_source_observation(context.id, frame)
        self._sources[frame] = artifact.id
        return artifact

    def record_file(self, frame, path, *, trace=None) -> InputContext:
        context = self.record_acquisition(frame, source_type='image file', source_description=Path(path).name)
        if trace is not None:
            self._record_acquisition_execution(context, trace)
        return context

    def _record_acquisition_execution(self, context, trace):
        store = self.repository.store
        execution = store.create_execution(context.id, trace.root.name)
        operations = {}
        try:
            store.transition(execution.id, Lifecycle.RUNNING)
            for span in trace.spans:
                operation = store.create_operation(execution.id, span.name, category='acquisition',
                                                   parent_operation_id=operations.get(span.parent_id),
                                                   thread_id=span.thread_id)
                operations[span.id] = operation.id
                store.record_operation_occurrence(
                    operation.id, occurrence_from_trace_span(trace, span, category='acquisition'))
            for operation_id in operations.values():
                store.transition(operation_id, Lifecycle.RUNNING)
            store.record_event(execution.id, 'image_acquired', artifact_ids=(self._image_artifact_id,))
            for operation_id in reversed(operations.values()):
                store.transition(operation_id, Lifecycle.COMPLETED)
            store.transition(execution.id, Lifecycle.COMPLETED)
            self.repository.link_result(execution.id, disposition='accepted', source_id=self._image_artifact_id)
            self.acquisition_execution_id = execution.id
        except Exception as error:
            try:
                # Close children before their parents and leave completed work intact.
                for operation_id in reversed(operations.values()):
                    if store.get(operation_id).status in (Lifecycle.PENDING, Lifecycle.RUNNING):
                        store.transition(operation_id, Lifecycle.CANCELLED)
                status = store.get(execution.id).status
                if status in (Lifecycle.PENDING, Lifecycle.RUNNING):
                    target = Lifecycle.CANCELLED if status == Lifecycle.PENDING else Lifecycle.FAILED
                    store.transition(execution.id, target, outcome=Outcome('recording_failed'))
            except Exception as cleanup_error:
                error.add_note(f'Acquisition execution cleanup failed: {cleanup_error}')
            raise

    def record_capture(self, frame, *, region: bool, trace=None) -> InputContext:
        description = 'Region capture' if region else 'Screen capture'
        context = self.record_acquisition(frame, source_type='region capture' if region else 'screen capture',
                                          source_description=description)
        if trace is not None:
            self._record_acquisition_execution(context, trace)
        return context
