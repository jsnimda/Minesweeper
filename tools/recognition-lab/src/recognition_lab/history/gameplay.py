"""Best-effort snapshots for one gameplay or recapture workflow."""
from dataclasses import asdict, replace

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome, OccurrenceTiming
from .resolution import IMAGE_TYPES, gameplay_cell_binding
from .solver import record_solver_input


_STAGES = {
    'batch': ('Mouse execution', 'gameplay'),
    'recapture': ('Recapture', 'acquisition'),
    'recognition': ('Cell recognition', 'recognition'),
    'analysis': ('Solver analysis', 'solver'),
}


class GameplayExecutionRecorder:
    def __init__(self, recorder, log_event):
        self.recorder = recorder
        self.log_event = log_event
        self._job = self._iteration = self._operation = None
        self._reused = None
        self._batch = None

    def started(self, controller, decision, plan):
        self._job = self._iteration = self._operation = None
        self._batch = None
        self._plan = self._image = self._cell = self._binding = self._board = self._analysis = None
        self._batch_report_evaluated = False
        self._reused = self._reused_grid = None
        context = self.recorder.context_for_workflow(controller.frame)
        if context is None:
            return
        w, frame, executor = controller.window, controller.frame, controller.executor
        solver = controller.solver_settings
        capture = frame.capture
        configuration = ConfigurationSnapshot({
            'workflow': 'single_step' if executor is not None else 'recapture_analyze',
            'gameplay': None if executor is None else {
                'auto_flag': controller.auto_flag, 'initial_delay_ms': w.solver_dashboard.initial_delay.value(),
                'pre_click_ms': executor.pre_click_ms, 'hold_ms': executor.hold_ms},
            'capture': {'backend': capture.backend, 'region': capture.region,
                        'high_resolution': capture.high_resolution, 'delay_ms': controller.capture_delay,
                        'reuse_mss': capture.backend == 'MSS' and w._mss_instance is not None},
            'recognition': w.recognition_controller._history_configuration('cell'),
            'solver': {'mode': solver.mode.value if hasattr(solver.mode, 'value') else solver.mode,
                       'use_global_mine_count': solver.use_global_mine_count, 'node_budget': solver.node_budget},
        })
        repo = self.recorder.repository
        execution = repo.store.create_execution(
            context.id, 'gameplay' if executor is not None else 'recapture and analyze',
            configuration=configuration)
        self._job = (context.id, execution.id)
        repo.store.transition(execution.id, Lifecycle.RUNNING)
        iteration = repo.store.create_iteration(execution.id, 'Gameplay step' if executor is not None else 'Refresh cycle')
        self._iteration = iteration.id
        repo.store.transition(iteration.id, Lifecycle.RUNNING)
        image = self._attempt(self.recorder.image_for_frame, frame)
        if image is not None:
            repo.store.add_input(execution.id, image.id)
        if decision is not None:
            request = decision.request
            recognition = request.recognition
            roles = {kind: None for kind in ('observation', 'detection', 'geometry', 'recognition',
                                             'solver_input', 'solver_result')}
            sources = self._attempt(w.recognition_history.solver_sources, recognition, context.id) or ()
            solver_sources = self._attempt(self._retain_solver, decision, context.id, sources) or ()
            candidates = {role: set() for role in roles}
            for identity in (*sources, *solver_sources):
                artifact = repo.store.get(identity)
                role = {'image': 'observation', 'gameplay_recapture': 'observation',
                        'recognition_detection': 'detection', 'recognition_geometry': 'geometry',
                        'recognition_cells': 'recognition'}.get(artifact.artifact_type, artifact.artifact_type)
                if role != 'observation' or image is None or image.id == identity:
                    candidates[role].add(identity)
            for role, identities in candidates.items():
                if len(identities) == 1:
                    roles[role], = identities
                    if image is None or image.id != roles[role]:
                        self._attempt(self._consume, execution.id, repo.store.get(roles[role]))
        else:
            decision = w.solver_controller.current_result
            recognition = w.session.selection.cell_result
            sources = (self._attempt(w.recognition_history.solver_sources, recognition, context.id) or ()
                       if recognition is not None else ())
            solver_sources = (self._attempt(self._retain_solver, decision, context.id, sources) or ()
                              if decision is not None else ())
        self._attempt(self._link_before, w.recognition_history, frame, image, recognition,
                      sources, solver_sources)
        if executor is not None:
            self._plan = repo.record_gameplay_plan(context.id, {
                'actions': tuple(asdict(action) for action in executor.actions),
                'targets': tuple({
                    'source_position': item.source_position,
                    'desktop_position': item.planned_desktop,
                    'basis': ('gameplay_unflag_policy' if item.action.kind == 'unflag'
                              else 'solver_mine_with_auto_flag' if item.action.kind == 'flag'
                              else 'gameplay_guess_policy' if plan.guess_probability is not None
                              else 'solver_safe'),
                } for item in executor.planned),
                'guess_probability': plan.guess_probability,
                'decision_inputs': roles,
                'grid': self._grid_identity(request.identity, request.generation, recognition.grid.detection_index),
                'desktop_mapping': asdict(executor.mapping),
            }, plan, decision.evidence, producer_id=execution.id)

    def _retain_solver(self, result, context_id, sources):
        repo = self.recorder.repository
        cell = next((identity for identity in sources
                     if repo.store.get(identity).artifact_type == 'recognition_cells'), None)
        if result.evidence is None or cell is None:
            return ()
        existing = self.recorder.solver_artifacts(result, context_id, cell)
        if existing:
            return existing
        board = record_solver_input(repo, context_id, None, result.logical_board)
        artifact = self.recorder.record_solver(result, context_id, board, cell)
        return board.id, artifact.id

    def _link_before(self, recognition_history, frame, image, recognition, sources, solver_sources):
        context_id, execution_id = self._job
        repo = self.recorder.repository
        refs = tuple(repo.store.get(identity) for identity in sources)
        source = next((item.id for item in refs if item.artifact_type in IMAGE_TYPES), None)
        evidence = [item.id for item in refs if item.artifact_type not in IMAGE_TYPES]
        if source is None and image is not None:
            source = image.id
            if recognition is not None and not evidence:
                artifact = recognition_history.retain_cell_input(recognition, frame, context_id)
                if artifact is not None:
                    evidence.append(artifact.id)
        evidence.extend(gameplay_cell_binding(repo, refs))
        evidence.extend(solver_sources)
        numeric = self._attempt(recognition_history.display_numeric, frame, context_id) or ()
        for identity in numeric:
            _, detection_id = repo.numeric_sources(identity)
            evidence.extend((detection_id, identity))
        repo.link_result(execution_id, role='before', disposition='existing' if source or evidence else 'unavailable',
                         source_id=source, artifacts=evidence)

    @staticmethod
    def _grid_identity(identity, generation, detection_index):
        return {'snapshot': str(identity.snapshot), 'kind': identity.kind, 'index': identity.index, 'subindex': identity.subindex,
                'generation': generation, 'detection_index': detection_index}

    def _consume(self, consumer, artifact):
        if artifact is None:
            return
        store = self.recorder.repository.store
        store.add_input(consumer, artifact.id)
        producer = artifact.producer_id
        if producer is not None and all(item.id != producer for item in store.predecessors(consumer)):
            store.add_dependency(producer, consumer)

    def stage_started(self, stage):
        if self._iteration is None:
            return
        store = self.recorder.repository.store
        name, category = _STAGES[stage]
        operation = store.create_operation(self._iteration, name, category=category)
        self._operation = operation.id
        if stage == 'batch':
            self._batch = operation.id
        store.transition(operation.id, Lifecycle.RUNNING)
        if stage == 'batch':
            self._consume(operation.id, self._plan)
        elif stage == 'recapture' and self._batch is not None:
            store.add_dependency(self._batch, operation.id)
        elif stage == 'recognition':
            self._attempt(self._consume, operation.id, self._image)
            for identity in (self._reused.detection, self._reused.geometry) if self._reused else ():
                if identity is not None:
                    self._attempt(self._consume, operation.id, store.get(identity))
        elif stage == 'analysis':
            self._consume(operation.id, self._cell)

    def _result(self, kind, payload, *, stage=False):
        if self._job is not None:
            context_id, execution_id = self._job
            producer = self._operation if stage else execution_id
            if producer is not None:
                return self.recorder.repository.record_result_payload(context_id, kind, payload, producer_id=producer)
        return None

    def batch_result(self, report):
        if not self._batch_report_evaluated:
            self._batch_report_evaluated = True
            self._result('gameplay_execution_report', asdict(report), stage=self._batch is not None)

    def bind_reused(self, recognition_history, identity, generation, grid):
        self._reused_grid = self._grid_identity(identity, generation, grid.detection_index)
        reused = recognition_history.capture_reused('detection', 'geometry')
        if self._job is not None:
            refs = recognition_history.retain_reused(reused, self._job[0])
            reused = replace(reused, **{kind: ref.id if ref is not None else None for kind, ref in refs.items()})
        self._reused = reused

    def recaptured(self, frame):
        if self._operation is not None:
            context_id, _ = self._job
            repo = self.recorder.repository
            self._image = repo.record_source_observation(context_id, frame,
                artifact_type='gameplay_recapture', producer_id=self._operation)
            capture = frame.capture
            self._result('gameplay_capture_metadata', {
                'observation': self._image.id, 'dimensions': frame.size,
                'desktop_mapping': asdict(frame.mapping) if frame.mapping is not None else None,
                'frame_metadata': asdict(frame.metadata) if frame.metadata is not None else None,
                'backend': capture.backend, 'region': capture.region,
                'high_resolution': capture.high_resolution,
                'reuse_mss': capture.reuse_mss,
            }, stage=True)

    def accept_recapture(self, frame, recognition_history, result):
        if self._image is not None:
            self.recorder.associate_observation(frame, self._image)
        if self._job is not None and self._reused is not None:
            context_id, _ = self._job
            recognition_history.associate_carried_geometry(result, self._reused, context_id)

    def recognition(self, value, identity, generation, recognition_history):
        if self._job is None:
            return
        store = self.recorder.repository.store
        inputs = {ref.artifact_type: ref for ref in store.input_artifacts(self._operation)}
        self._cell = recognition_history.record_cells(
            value, self._image, inputs.get('recognition_detection'), inputs.get('recognition_geometry'),
            producer=self._operation,
        )
        if self._cell is not None:
            self._binding = self._result('gameplay_recognition_binding', {
                'grid': self._grid_identity(identity, generation, value.grid.detection_index),
                'reused_grid': self._reused_grid,
                'geometry_carried': value.source_result.carried_geometry,
                'recognition': self._cell.id,
            }, stage=True)

    def analysis(self, value):
        if self._operation is None:
            return
        self._board = self._attempt(record_solver_input, self.recorder.repository, self._job[0],
                                    self._operation, value.logical_board)
        if self._board is not None:
            self._analysis = self._attempt(
                self.recorder.record_solver, value, self._job[0], self._board,
                self._cell.id if self._cell is not None else None, producer_id=self._operation)
        if value.execution_trace is not None:
            self._result('solver_trace', value.execution_trace, stage=True)

    def _attempt(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            self.log_event('error', 'history', f'Gameplay recording failed: {type(exc).__name__}: {exc}', None)

    def _close(self, identity, error, cancelled):
        store = self.recorder.repository.store
        status = Lifecycle.CANCELLED if cancelled else Lifecycle.FAILED if error else Lifecycle.COMPLETED
        outcome = Outcome('cancelled' if cancelled else 'workflow_failure', error) if error or cancelled else None
        if store.get(identity).status == Lifecycle.PENDING:
            status = Lifecycle.CANCELLED
            outcome = Outcome('recording_incomplete', error)
        store.transition(identity, status, outcome=outcome)

    def stage_finished(self, measurement, error=None, cancelled=False):
        if self._operation is None:
            return
        store = self.recorder.repository.store
        operation = store.get(self._operation)
        if measurement is not None:
            start, end, thread = measurement
            self._attempt(store.record_operation_occurrence, operation.id, OccurrenceTiming(
                'perf_counter_ns', start, end, self._job[1],
                tuple(name for name, _ in _STAGES.values()).index(operation.name) + 1,
                None, category=operation.category, thread_id=thread))
        self._operation = None
        self._attempt(self._close, operation.id, error, cancelled)

    def finished(self, report, error, cancelled, measurement, timing_summary):
        if self._job is None:
            return
        context_id, execution_id = self._job
        if report is not None and not self._batch_report_evaluated:
            if self._batch is not None:
                report = replace(report, actions=())
            self._attempt(self.recorder.repository.record_result_payload, context_id,
                          'gameplay_execution_report', asdict(report), producer_id=self._batch or execution_id)
        self._attempt(self.stage_finished, measurement, error, cancelled)
        store = self.recorder.repository.store
        # Close descendants in order even when an earlier recording call failed.
        for iteration in store.children(execution_id):
            for operation in store.children(iteration.id):
                if operation.status in (Lifecycle.PENDING, Lifecycle.RUNNING):
                    self._attempt(self._close, operation.id, error, cancelled)
            self._attempt(self._close, iteration.id, error, cancelled)
        if self._image is not None:
            evidence = [item.id for item in (self._cell, self._binding, self._board, self._analysis)
                        if item is not None]
            if self._binding is not None and self._reused is not None:
                evidence.extend(identity for identity in (self._reused.detection, self._reused.geometry)
                                if identity is not None)
            complete = (self._analysis is not None and self._binding is not None
                        and all(self.recorder.repository.cell_sources(self._cell.id))
                        and not error and not cancelled)
            self._attempt(self.recorder.repository.link_result, execution_id, role='after',
                          disposition='accepted' if complete else 'partial',
                          source_id=self._image.id, artifacts=evidence)
        self._attempt(self._close, execution_id, error, cancelled)
        self._attempt(store.record_event, execution_id, 'gameplay_timing', detail=timing_summary)
        self._job = self._iteration = self._operation = None
        self._reused = None
