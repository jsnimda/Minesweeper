"""Best-effort snapshots for one gameplay or recapture workflow."""
from dataclasses import asdict

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome, OccurrenceTiming
from .result_snapshots import cell_result_snapshot
from .solver import _snapshot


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
        self._batch = None

    def started(self, controller):
        self._job = self._iteration = self._operation = None
        self._batch = None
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
                        'high_resolution': capture.high_resolution, 'delay_ms': controller.capture_delay},
            'recognition': w.recognition_controller._history_configuration('cell'),
            'solver': {'mode': solver.mode.value if hasattr(solver.mode, 'value') else solver.mode,
                       'total_mines': solver.total_mines, 'node_budget': solver.node_budget},
        })
        repo = self.recorder.repository
        execution = repo.store.create_execution(context.id, 'gameplay' if executor is not None else 'recapture and analyze',
                                                configuration=configuration)
        self._job = (context.id, execution.id)
        repo.store.transition(execution.id, Lifecycle.RUNNING)
        iteration = repo.store.create_iteration(execution.id, 'Gameplay step' if executor is not None else 'Refresh cycle')
        self._iteration = iteration.id
        repo.store.transition(iteration.id, Lifecycle.RUNNING)
        image = self.recorder.image_for_frame(frame)
        if image is not None:
            repo.store.add_input(execution.id, image.id)
        if executor is not None:
            self._result('gameplay_plan', {'actions': tuple(asdict(action) for action in executor.actions)})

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

    def _result(self, kind, payload, *, stage=False):
        if self._job is not None:
            context_id, execution_id = self._job
            producer = self._operation if stage else execution_id
            if producer is not None:
                self.recorder.repository.record_result_payload(context_id, kind, payload, producer_id=producer)

    def recaptured(self, frame):
        if self._operation is not None:
            context_id, _ = self._job
            repo = self.recorder.repository
            image = repo.store.create_artifact(context_id, 'gameplay_recapture', producer_id=self._operation)
            repo.register_image(image.id, frame.image)

    def recognition(self, value):
        self._result('recognition_cells', cell_result_snapshot(value), stage=True)

    def analysis(self, value):
        self._result('solver_result', {'analysis': _snapshot(asdict(value.analysis)), 'duration_ms': value.duration_ms},
                     stage=True)

    def _attempt(self, fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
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
        if report is not None:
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
        self._attempt(self._close, execution_id, error, cancelled)
        self._attempt(store.record_event, execution_id, 'gameplay_timing', detail=timing_summary)
        self._job = self._iteration = self._operation = None
