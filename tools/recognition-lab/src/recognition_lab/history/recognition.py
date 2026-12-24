"""GUI-thread lifecycle recording for independently scheduled recognition jobs."""
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome
from ..execution.model import ArtifactReference
from .repository import GeometryBinding
from .resolution import IMAGE_TYPES, resolve_state
from .stage_traces import stage_evidence
from .trace_timing import occurrence_from_trace_span


RECOGNITION_LABELS = frozenset({
    'all recognition', 'yolo recognition', 'geometry recognition',
    'cell recognition', 'numeric recognition',
})


@dataclass(frozen=True)
class ReusedArtifacts:
    detection: str | None = None
    geometry: str | None = None
    result: object | None = None
    frame: object | None = None
    kinds: tuple[str, ...] = ()


@dataclass
class _Job:
    operation: object
    execution_id: str
    terminal: Lifecycle | None = None
    outcome: Outcome | None = None
    pending_operations: dict = field(default_factory=dict)
    trace_processed: bool = False
    stage_operations: list = field(default_factory=list)
    disposition: str | None = None
    display_geometry: str | None = None
    displayed_cells: tuple[str, ...] = ()
    displayed_numeric: tuple[str, ...] = ()


class RecognitionExecutionRecorder:
    """Observe existing job signals without scheduling or recording worker spans.

    The caller invokes these methods on the GUI thread. Worker outcomes and publication disposition are recorded independently.
    Lifecycle timing measures GUI-side scheduling and delivery.
    """
    def __init__(self, recorder, log_event, session=None):
        self.recorder = recorder
        self.log_event = log_event
        self._jobs = {}
        self._session = session
        self._live_artifacts = {}
        self._cells = WeakKeyDictionary()
        self._numeric = WeakKeyDictionary()
        self._detections = WeakKeyDictionary()
        self._geometries = WeakKeyDictionary()

    def clear_associations(self):
        """Drop recorded IDs and request bindings after History has been cleared."""
        self._live_artifacts.clear()
        self._cells.clear()
        self._numeric.clear()
        self._detections.clear()
        self._geometries.clear()
        self._jobs.clear()

    def cell_artifact(self, recognition, context_id):
        evidence = recognition.evidence
        artifact_id = self._cells.get(evidence, {}).get(context_id) if evidence is not None else None
        repository = self.recorder.repository
        sources = repository.cell_sources(artifact_id)
        if sources is not None and all(repository.has_payload(identity) for identity in sources if identity is not None):
            return repository.store.get(artifact_id)
        return None

    def solver_sources(self, recognition, context_id):
        """Resolve inputs bound to this published cell result."""
        evidence = recognition.evidence
        if evidence is None:
            return ()
        cell = self.retain_cell_input(recognition, evidence.source, context_id)
        if cell is None:
            return ()
        identities = self.recorder.repository.cell_sources(cell.id)
        return (cell.id, *(identity for identity in identities if identity is not None))

    def retain_cell_input(self, recognition, frame, context_id):
        """Retain an exact Live input with no fabricated producer."""
        evidence = recognition.evidence
        if evidence is None or evidence.source is not frame:
            return None
        artifact = self.cell_artifact(recognition, context_id)
        if artifact is not None and all(self.recorder.repository.cell_sources(artifact.id)):
            return artifact
        source = self.recorder.image_for_frame(frame)
        if source is None or source.input_context_id != context_id:
            return None
        result = recognition.source_result
        detection = self._retain_detection_input(result, frame, context_id)
        geometry = self._retain_geometry_input(result, frame, context_id, detection=detection)
        return self.record_cells(recognition, source, detection, geometry)

    def record_cells(self, recognition, source, detection, geometry, *, producer=None):
        repository = self.recorder.repository
        evidence = recognition.publish(repository.source(source.id))
        context_id = source.input_context_id
        artifact = self.cell_artifact(recognition, context_id)
        detection_id = detection.id if detection is not None else None
        geometry_id = geometry.id if geometry is not None else None
        if artifact is None or repository.cell_sources(artifact.id) != (source.id, detection_id, geometry_id):
            artifact = repository.record_cells(
                evidence, source.id, detection_id=detection_id, geometry_id=geometry_id, producer_id=producer,
            )
            self._cells.setdefault(evidence, {})[context_id] = artifact.id
        return artifact

    def _record_numeric(self, value, source, detection, *, producer=None):
        repository = self.recorder.repository
        evidence = value.publish(repository.source(source.id))
        context_id = source.input_context_id
        bindings = self._numeric.setdefault(evidence, {})
        identity = bindings.get(context_id)
        if identity is not None and repository.has_payload(identity):
            if repository.numeric_sources(identity) != (source.id, detection.id):
                raise ValueError('Numeric evidence belongs to different upstream recognition')
            return repository.store.get(identity)
        ref = repository.record_numeric(evidence, source.id, detection.id, producer_id=producer)
        bindings[context_id] = ref.id
        return ref

    def display_numeric(self, frame, context_id, *, exclude_index=None):
        """Capture compatible Live evidence for display at workflow startup."""
        if self._session is None or self._session.frame is not frame:
            return ()
        result = self._session.result
        if result is None or result.detection_result is None:
            return ()
        source = self.recorder.image_for_frame(frame)
        if source is None or source.input_context_id != context_id:
            return ()
        identities = []
        selection = self._session.selection
        for index in sorted(selection.numeric_results):
            if index == exclude_index:
                continue
            value = selection.current_numeric_result(index, frame.image)
            evidence = getattr(value, 'evidence', None)
            if (evidence is None or evidence.source is not frame
                    or evidence.detection is not result.detection_result):
                continue
            detection = self._retain_detection_input(result, frame, context_id)
            if detection is not None:
                ref = self._record_numeric(value, source, detection)
                identities.append(ref.id)
        return tuple(identities)

    def _retain_detection_input(self, result, frame, context_id, *, retain=True):
        detection = result.detection_result if result is not None else None
        if (detection is None or detection.source is None or frame is None
                or (detection.source is not frame and result.detection_indices is None)):
            return None
        repository = self.recorder.repository
        artifact_id = self._detections.get(detection)
        if artifact_id is not None and repository.has_payload(artifact_id):
            ref = repository.store.get(artifact_id)
            if ref.input_context_id == context_id:
                return ref
        if not retain:
            return None
        source = self.recorder.image_for_frame(detection.source)
        if source is None or source.input_context_id != context_id:
            return None
        ref = repository.record_detection(source.id, detection)
        self._detections[detection] = ref.id
        return ref

    def _retain_geometry_input(self, result, frame, context_id, *, producer=None, detection=None):
        if result is None or frame is None or result.geometry_evidence is None:
            return None
        evidence = result.geometry_evidence
        if result.detection_result is not evidence.detection:
            return None
        if (result.carried_frame or evidence.source) is not frame:
            return None
        source = self.recorder.image_for_frame(evidence.source)
        display = self.recorder.image_for_frame(frame)
        if source is None or display is None or source.input_context_id != context_id:
            return None
        if detection is None and producer is None:
            detection = self._retain_detection_input(result, frame, context_id)
        repository = self.recorder.repository
        binding = GeometryBinding(source.id, display.id, detection.id if detection is not None else None,
                                  result.geometry_indices, result.detection_indices)
        retained = self._geometries.get(evidence)
        if producer is None and retained is not None:
            identity, saved = retained
            if saved == binding and repository.has_payload(identity):
                return repository.store.get(identity)
        ref = repository.record_geometry(evidence, binding, producer_id=producer)
        self._geometries[evidence] = (ref.id, binding)
        return ref

    def retain_reused(self, reused, context_id, *, kinds=None, bind_display=False):
        refs = {}
        for kind in reused.kinds if kinds is None else kinds:
            ref = self._reused_artifact(kind, getattr(reused, kind), context_id)
            if ref is not None and kind == 'geometry' and bind_display:
                binding = self.recorder.repository.geometry_binding(ref.id)
                if binding is None or self.recorder.repository.source(binding.display_id) is not reused.frame:
                    ref = None
            if ref is None:
                if kind == 'detection' and reused.result is not None:
                    already_recorded = self._detections.get(reused.result.detection_result) if reused.result.detection_result else None
                    if already_recorded is not None and self.recorder.repository.has_payload(already_recorded):
                        refs[kind] = None
                        continue
                retain = self._retain_detection_input if kind == 'detection' else self._retain_geometry_input
                ref = retain(reused.result, reused.frame, context_id)
            refs[kind] = ref
        return refs

    def live_artifact(self, kind):
        """Resolve the current detection or geometry artifact, if still valid."""
        if kind not in ('detection', 'geometry') or self._session is None:
            return None
        context = self.recorder.current_context
        if kind == 'detection':
            if context is None:
                return None
            return self._retain_detection_input(self._session.result, self._session.frame, context.id, retain=False)
        identity = getattr(self._session.selection, f'{kind}_identity')
        association = self._live_artifacts.get(kind)
        if context is None or identity is None or association is None:
            return None
        token, context_id, artifact_id = association
        if token is not identity or context_id != context.id:
            return None
        try:
            artifact = self.recorder.repository.store.get(artifact_id)
        except KeyError:
            return None
        if (not isinstance(artifact, ArtifactReference) or artifact.input_context_id != context.id
                or artifact.artifact_type != f'recognition_{kind}'):
            return None
        return artifact

    def _associate(self, kind, result, artifact, context_id):
        if self._session is None or self._session.result is not result:
            return
        identity = getattr(self._session.selection, f'{kind}_identity')
        self._live_artifacts.pop(kind, None)
        context = self.recorder.current_context
        if artifact is not None and identity is not None and context is not None and context.id == context_id:
            self._live_artifacts[kind] = (identity, context_id, artifact.id)

    def associate_carried_geometry(self, result, reused, context_id):
        artifact = self._reused_artifact('geometry', reused.geometry, context_id)
        self._associate('geometry', result, artifact, context_id)

    def capture_reused(self, *kinds):
        """Capture IDs while the live inputs are being bound to a request."""
        captured = {}
        for kind in kinds:
            try:
                artifact = self.live_artifact(kind)
                captured[kind] = None if artifact is None else artifact.id
            except Exception as exc:
                self.log_event('error', 'history',
                               f'Recognition recording failed: {type(exc).__name__}: {exc}', None)
        return ReusedArtifacts(**captured, kinds=kinds,
                               result=self._session.result if self._session is not None else None,
                               frame=self._session.frame if self._session is not None else None)

    def _reused_artifact(self, kind, artifact_id, context_id):
        if artifact_id is None:
            return None
        try:
            artifact = self.recorder.repository.store.get(artifact_id)
        except KeyError:
            return None
        if (isinstance(artifact, ArtifactReference) and artifact.input_context_id == context_id
                and artifact.artifact_type == f'recognition_{kind}'):
            return artifact
        return None

    def _log_failure(self, operation, exc):
        self.log_event('error', 'history', f'Recognition recording failed: {type(exc).__name__}: {exc}', operation.job)

    def started(self, operation, frame):
        if operation.label not in RECOGNITION_LABELS or frame is None:
            return
        execution = None
        store = self.recorder.repository.store
        try:
            context = self.recorder.context_for_workflow(frame)
            if context is None:
                return
            artifact = self.recorder.image_for_frame(frame)
            if artifact is None:
                return
            supplier = getattr(operation, 'history_configuration', None)
            if supplier is None:
                raise ValueError('Recognition request has no configuration supplier')
            configuration = ConfigurationSnapshot(supplier())
            execution = store.create_execution(
                context.id, operation.label, configuration=configuration)
            item = _Job(operation, execution.id)
            self._jobs[operation.job] = item
            store.add_input(execution.id, artifact.id)
            store.transition(execution.id, Lifecycle.RUNNING)
            reused = getattr(operation, 'history_reused_inputs', None)
            if reused is not None:
                if reused.frame is not frame:
                    return
                for kind in reused.kinds:
                    try:
                        ref = self.retain_reused(reused, context.id, kinds=(kind,), bind_display=True)[kind]
                        if ref is None:
                            continue
                        if kind == 'geometry' and operation.label == 'numeric recognition':
                            self._jobs[operation.job].display_geometry = ref.id
                        else:
                            store.add_input(execution.id, ref.id)
                    except Exception as exc:
                        self._log_failure(operation, exc)
            if self._session is not None and operation.label in ('cell recognition', 'numeric recognition'):
                displayed = []
                for _, value in self._session.selection.cell_results():
                    if value.evidence is None or value.evidence.source is not frame:
                        continue
                    try:
                        existing = self.cell_artifact(value, context.id)
                        if existing is None and operation.label == 'cell recognition':
                            existing = self.retain_cell_input(value, frame, context.id)
                        if existing is not None:
                            displayed.append(existing.id)
                    except Exception as exc:
                        self._log_failure(operation, exc)
                item.displayed_cells = tuple(displayed)
            if operation.label in ('geometry recognition', 'cell recognition', 'numeric recognition'):
                target = configuration.values.get('numeric', {}).get('detection_index')
                try:
                    item.displayed_numeric = self.display_numeric(frame, context.id, exclude_index=target)
                except Exception as exc:
                    self._log_failure(operation, exc)
        except Exception as exc:
            self._log_failure(operation, exc)
            if execution is not None:
                self._finish(operation, Lifecycle.CANCELLED, Outcome('recording_failed'))

    def execution_id(self, job):
        item = self._jobs.get(job)
        return item.execution_id if item is not None else None

    def record_attempt_trace(self, job, trace):
        item = self._jobs.get(job)
        if item is None or item.trace_processed or trace is None:
            return
        item.trace_processed = True
        repository = self.recorder.repository
        try:
            execution = repository.store.get(item.execution_id)
            repository.record_result_payload(execution.input_context_id, 'recognition_trace', trace,
                                              producer_id=execution.id)
        except Exception as exc:
            self._log_failure(item.operation, exc)

    def _finish(self, operation, status, outcome=None):
        item = self._jobs.get(operation.job)
        if item is None:
            return
        # Once observed, the intended outcome survives failed writes and cannot
        # be reclassified by a later finished signal or another job.
        if item.terminal is None:
            item.terminal, item.outcome = status, outcome
        store = self.recorder.repository.store
        for identity, (target, target_outcome) in tuple(item.pending_operations.items()):
            try:
                current = store.get(identity)
                if current.status == Lifecycle.PENDING and target in (Lifecycle.COMPLETED, Lifecycle.FAILED):
                    store.transition(identity, Lifecycle.RUNNING)
                store.transition(identity, target, outcome=target_outcome)
            except Exception as exc:
                self._log_failure(item.operation, exc)
            else:
                del item.pending_operations[identity]
        if item.pending_operations:
            return
        try:
            self._link_result(item)
        except Exception as exc:
            self._log_failure(item.operation, exc)
        try:
            store.transition(item.execution_id, item.terminal, outcome=item.outcome)
        except Exception as exc:
            self._log_failure(item.operation, exc)
        else:
            self._jobs.pop(operation.job, None)

    def _record_trace(self, item, kind, result, execution):
        """Import known stage spans once; lifecycle timestamps reflect registration."""
        if item.trace_processed:
            return
        item.trace_processed = True
        repository, store = self.recorder.repository, self.recorder.repository.store
        owner = result.result if kind == 'all' else result
        trace = getattr(owner, 'execution_trace', None)
        if trace is not None:
            try:
                repository.record_result_payload(execution.input_context_id, 'recognition_trace', trace,
                                                 producer_id=execution.id)
            except Exception as exc:
                self._log_failure(item.operation, exc)
        try:
            stages = list(stage_evidence(kind, result, trace))
        except Exception as exc:
            self._log_failure(item.operation, exc)
            return
        for name, category, span, target, target_outcome in stages:
            try:
                record = store.create_operation(execution.id, name, category=category,
                                                thread_id=None if span is None else span.thread_id)
            except Exception as exc:
                self._log_failure(item.operation, exc)
                continue
            item.stage_operations.append((category, name, span, target, record.id))
            # Actual recognition outcome is independent of any History write.
            item.pending_operations[record.id] = (target, target_outcome)
            if span is not None:
                try:
                    store.record_operation_occurrence(record.id, occurrence_from_trace_span(trace, span, category=category))
                except Exception as exc:
                    self._log_failure(item.operation, exc)
            try:
                if target in (Lifecycle.COMPLETED, Lifecycle.FAILED):
                    store.transition(record.id, Lifecycle.RUNNING)
                store.transition(record.id, target, outcome=target_outcome)
            except Exception as exc:
                self._log_failure(item.operation, exc)
            else:
                del item.pending_operations[record.id]

    def record_result(self, job, kind, result):
        """Register only values accepted by the recognition controller on the GUI thread."""
        item = self._jobs.get(job)
        if item is None or item.terminal is not None:
            return
        operation = item.operation
        repository = self.recorder.repository
        try:
            execution = repository.store.get(item.execution_id)
        except Exception as exc:
            self._log_failure(operation, exc)
            return

        self._record_trace(item, kind, result, execution)
        item.disposition = 'accepted'
        if kind == 'all':
            if (result.geometry_error or result.error or result.cell_errors or result.numeric_errors
                    or any(grid.accepted_geometry is None for grid in result.result.grids)):
                item.disposition = 'partial'
        elif kind == 'geometry':
            rejected = sum(grid.accepted_geometry is None for grid in result.grids)
            if rejected:
                item.disposition = 'rejected' if rejected == len(result.grids) else 'partial'

        store = repository.store
        stages = item.stage_operations

        def find_operation(category, expected_name, *, producer=False):
            statuses = (Lifecycle.COMPLETED,) if producer else (Lifecycle.COMPLETED, Lifecycle.FAILED)
            candidates = [identity for cat, name, span, status, identity in stages
                          if cat == category and name == expected_name and span is not None
                          and status in statuses]
            return candidates[0] if len(candidates) == 1 else None

        def attempt(action):
            try:
                return action()
            except Exception as exc:
                self._log_failure(operation, exc)
                return None

        def record_cell(value, producer, detection, geometry):
            def publish():
                source, = (ref for ref in store.input_artifacts(execution.id) if ref.artifact_type in IMAGE_TYPES)
                detected = detection
                if detected is None and geometry is not None:
                    binding = repository.geometry_binding(geometry.id)
                    if binding.detection_id is not None:
                        detected = store.get(binding.detection_id)
                return self.record_cells(value, source, detected, geometry, producer=producer or execution.id)
            return attempt(publish)

        def record_detection(result, producer):
            def publish():
                source, = (ref for ref in store.input_artifacts(execution.id) if ref.artifact_type in IMAGE_TYPES)
                frame = repository.source(source.id)
                if frame is None:
                    raise ValueError('Detection publication requires a shared acquisition')
                detection = result.publish_detection(frame)
                ref = repository.record_detection(source.id, detection, producer_id=producer or execution.id)
                self._detections[detection] = ref.id
                return ref
            return attempt(publish)

        def consume(consumer, artifact, producer):
            if consumer is None or consumer == producer:
                return
            if artifact is not None:
                attempt(lambda: store.add_input(consumer, artifact.id))
            if producer is not None:
                attempt(lambda: store.add_dependency(producer, consumer))

        def measured_image_consumer(category, name, span, status):
            if span is None or status not in (Lifecycle.COMPLETED, Lifecycle.FAILED):
                return False
            if kind != 'all':
                expected = {'yolo': ('detection', 'Detection API'), 'geometry': ('geometry', 'Geometry API'),
                            'cell': ('cell', 'Cell recognition API'), 'numeric': ('numeric', 'Numeric recognition API')}.get(kind)
                # A delivered standalone result establishes a successful call.
                return status == Lifecycle.COMPLETED and expected == (category, name)
            grid = result.result
            if (category, name) in (('detection', 'Detection stage'), ('geometry', 'Geometry stage')):
                return True
            if category == 'cell' and name.startswith('Grid (detection '):
                return True
            if (category, name) == ('cell', 'Cell recognition stage'):
                return grid.cell_target() is not None
            if category == 'numeric':
                return any(d.name in ('timer', 'mine_counter') and name == f'{d.name} (detection {i + 1})'
                           for i, d in enumerate(grid.detections))
            return False

        # Record image consumption only for identifiable pipeline call sites.
        try:
            inputs = tuple(a for a in store.input_artifacts(execution.id) if a.artifact_type == 'image')
            if len(inputs) == 1:
                for category, name, span, status, identity in stages:
                    if measured_image_consumer(category, name, span, status):
                        attempt(lambda identity=identity: store.add_input(identity, inputs[0].id))
        except Exception as exc:
            self._log_failure(operation, exc)

        if kind in ('geometry', 'cell', 'numeric'):
            reused = getattr(operation, 'history_reused_inputs', None)
            consumer = find_operation(kind, {'geometry': 'Geometry API', 'cell': 'Cell recognition API',
                                             'numeric': 'Numeric recognition API'}[kind])
            if reused is not None and consumer is not None:
                for input_kind in (('detection', 'geometry') if kind == 'cell' else ('detection',)):
                    try:
                        refs = [ref for ref in store.input_artifacts(execution.id)
                                if ref.artifact_type == f'recognition_{input_kind}']
                        if len(refs) != 1:
                            continue
                        ref, = refs
                        if all(existing.id != ref.id for existing in store.input_artifacts(consumer)):
                            attempt(lambda: store.add_input(consumer, ref.id))
                        producer = store.artifact_producer(ref.id)
                        if producer is not None and all(p.id != producer.id for p in store.predecessors(consumer)):
                            attempt(lambda: store.add_dependency(producer.id, consumer))
                    except Exception as exc:
                        self._log_failure(operation, exc)

        def record_numeric(value, detection, producer=None):
            if detection is None:
                raise ValueError('Numeric output requires its detection artifact')
            source, = (ref for ref in store.input_artifacts(execution.id) if ref.artifact_type in IMAGE_TYPES)
            return self._record_numeric(value, source, detection, producer=producer or execution.id)

        if kind == 'all':
            detected = find_operation('detection', 'Detection stage', producer=True)
            geometry = find_operation('geometry', 'Geometry stage', producer=True)
            geometry_consumer = find_operation('geometry', 'Geometry stage')
            cells = find_operation('cell', 'Cell recognition stage', producer=True)
            cell_consumer = find_operation('cell', 'Cell recognition stage')
            grid = result.result
            detection_ref = record_detection(grid, detected)
            frame = self._execution_frame(execution)
            geometry_ref = attempt(lambda: self._record_geometry_output(
                grid, frame, execution, geometry, detection_ref))
            self._associate('geometry', grid, geometry_ref, execution.input_context_id)
            # Run All passes the detected result to geometry and to each numeric
            # attempt; cell recognition is invoked only with an accepted grid.
            consume(geometry_consumer, detection_ref, detected)
            values = result.cell_results
            if cell_consumer is not None and grid.cell_target() is not None:
                consume(cell_consumer, detection_ref, detected)
                consume(cell_consumer, geometry_ref, geometry)
            indices = set(values) | set(result.cell_errors)
            for index in sorted(indices):
                name = f'Grid (detection {index + 1})'
                consumer = find_operation('cell', name)
                producer = find_operation('cell', name, producer=True)
                if consumer is None and len(indices) == 1:
                    consumer, producer = cell_consumer, cells
                if consumer != cell_consumer:
                    consume(consumer, detection_ref, detected)
                    consume(consumer, geometry_ref, geometry)
                value = values.get(index)
                if value is not None:
                    record_cell(value, producer, detection_ref, geometry_ref)
            for index, detection in enumerate(grid.detections):
                if detection.name in ('timer', 'mine_counter'):
                    consumer = find_operation('numeric', f'{detection.name} (detection {index + 1})')
                    consume(consumer, detection_ref, detected)
            for index, value in result.numeric_results.items():
                def publish():
                    if (type(index) is not int or not 0 <= index < len(grid.detections)
                            or value.detection_index != index or value.detection is not grid.detections[index]):
                        raise ValueError('Numeric output does not match its detection')
                    evidence = value.evidence
                    original = index if grid.detection_indices is None else grid.detection_indices[index]
                    if (value.source_result is not grid if evidence is None else
                            evidence.detection is not grid.detection_result
                            or evidence.original_detection_index != original):
                        raise ValueError('Numeric output does not match its detection')
                    expected = f'{grid.detections[index].name} (detection {index + 1})'
                    return record_numeric(value, detection_ref, find_operation('numeric', expected, producer=True))
                if attempt(publish) is None:
                    item.disposition = 'partial'
        elif kind == 'yolo':
            record_detection(result, find_operation('detection', 'Detection API', producer=True))
        elif kind == 'geometry':
            producer = find_operation('geometry', 'Geometry API', producer=True)
            detections = [ref for ref in store.input_artifacts(execution.id)
                          if ref.artifact_type == 'recognition_detection']
            ref = attempt(lambda: self._record_geometry_output(
                result, self._execution_frame(execution), execution, producer,
                detections[0] if len(detections) == 1 else None))
            self._associate('geometry', result, ref, execution.input_context_id)
        elif kind == 'cell':
            inputs = {ref.artifact_type: ref for ref in store.input_artifacts(execution.id)}
            geometry = inputs.get('recognition_geometry')
            artifact = record_cell(result, find_operation('cell', 'Cell recognition API', producer=True),
                                   inputs.get('recognition_detection'), geometry)
            # A standalone result on a recapture can establish its own display
            # binding even if the gameplay recognition on that frame failed.
            if artifact is not None and geometry is not None and result.source_result.carried_geometry:
                self._associate('geometry', result.source_result, geometry, execution.input_context_id)
        elif kind == 'numeric':
            detection = next((ref for ref in store.input_artifacts(execution.id)
                              if ref.artifact_type == 'recognition_detection'), None)
            attempt(lambda: record_numeric(result, detection,
                                           find_operation('numeric', 'Numeric recognition API', producer=True)))

    def _execution_frame(self, execution):
        repository = self.recorder.repository
        source, = (ref for ref in repository.store.input_artifacts(execution.id) if ref.artifact_type in IMAGE_TYPES)
        return repository.source(source.id)

    def _record_geometry_output(self, result, frame, execution, producer, detection):
        if frame is None:
            return None
        result.publish_geometry(frame, completed=execution.name == 'geometry recognition')
        return self._retain_geometry_input(result, frame, execution.input_context_id,
                                           producer=producer or execution.id, detection=detection)

    def _link_result(self, item):
        repository = self.recorder.repository
        store = repository.store
        execution = store.get(item.execution_id)
        if execution.recognition_results:
            return
        if item.disposition not in ('accepted', 'partial', 'rejected'):
            repository.link_result(execution.id, disposition=item.disposition or 'unavailable')
            return
        state = resolve_state(repository, execution.id)
        source, = (ref for ref in store.input_artifacts(execution.id) if ref.artifact_type in IMAGE_TYPES)
        outputs = tuple(entry for entry in state.artifacts
                        if entry.available and 'output' in entry.roles
                        and entry.reference.artifact_type in (
                            'recognition_detection', 'recognition_geometry', 'recognition_cells',
                            'recognition_numeric'))
        if not outputs:
            repository.link_result(execution.id, disposition='unavailable')
            return

        identities = [entry.reference.id for entry in outputs]
        inputs = store.input_artifacts(execution.id)
        if item.display_geometry is not None:
            inputs += (store.get(item.display_geometry),)
        for ref in inputs:
            binding = repository.geometry_binding(ref.id)
            if binding is not None and binding.display_id == source.id:
                identities.append(ref.id)
                if binding.detection_id is not None:
                    identities.append(binding.detection_id)
        for entry in state.artifacts:
            if (entry.available and entry.reference.artifact_type in ('recognition_detection', 'recognition_geometry')
                    and entry.observation_ids == (source.id,)):
                identities.append(entry.reference.id)
        identities.extend(item.displayed_cells)
        identities.extend(item.displayed_numeric)
        repository.link_result(execution.id, disposition=item.disposition, source_id=source.id, artifacts=identities)

    def succeeded(self, operation):
        item = self._jobs.get(operation.job)
        if item is not None and item.disposition is None:
            item.disposition = 'obsolete'
        self._finish(operation, Lifecycle.COMPLETED)

    def discarded(self, operation, trace, error=None, cancelled=False):
        item = self._jobs.get(operation.job)
        if item is None:
            return
        self.record_attempt_trace(operation.job, trace)
        item.disposition = 'obsolete'
        if error is None:
            self.succeeded(operation)
        else:
            self.failed(operation, error, cancelled=cancelled)

    def failed(self, operation, error, *, cancelled=False):
        status = Lifecycle.CANCELLED if cancelled else Lifecycle.FAILED
        self._finish(operation, status, Outcome('worker_cancelled' if cancelled else 'worker_failure', error))

    def finished(self):
        for item in tuple(self._jobs.values()):
            self._finish(item.operation, Lifecycle.CANCELLED, Outcome('result_not_delivered'))
