"""Best-effort snapshots for one gameplay or recapture workflow."""
from dataclasses import asdict

from ..execution import ConfigurationSnapshot, Lifecycle, Outcome
from .result_snapshots import cell_result_snapshot
from .solver import _snapshot


class GameplayExecutionRecorder:
    def __init__(self, recorder, log_event):
        self.recorder = recorder
        self.log_event = log_event
        self._job = None

    def started(self, controller):
        self._job = None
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
        image = self.recorder.image_for_frame(frame)
        if image is not None:
            repo.store.add_input(execution.id, image.id)
        if executor is not None:
            self._result('gameplay_plan', {'actions': tuple(asdict(action) for action in executor.actions)})

    def _result(self, kind, payload):
        if self._job is not None:
            context_id, execution_id = self._job
            self.recorder.repository.record_result_payload(context_id, kind, payload, producer_id=execution_id)

    def recaptured(self, frame):
        if self._job is not None:
            context_id, execution_id = self._job
            repo = self.recorder.repository
            image = repo.store.create_artifact(context_id, 'gameplay_recapture', producer_id=execution_id)
            repo.register_image(image.id, frame.image)

    def recognition(self, value):
        self._result('recognition_cells', cell_result_snapshot(value))

    def analysis(self, value):
        self._result('solver_result', {'analysis': _snapshot(asdict(value.analysis)), 'duration_ms': value.duration_ms})

    def finished(self, report, error, cancelled):
        if self._job is None:
            return
        if report is not None:
            try:
                self._result('gameplay_execution_report', asdict(report))
            except Exception as exc:
                self.log_event('error', 'history', f'Gameplay recording failed: {type(exc).__name__}: {exc}', None)
        _, execution_id = self._job
        self._job = None
        status = Lifecycle.CANCELLED if cancelled else Lifecycle.FAILED if error else Lifecycle.COMPLETED
        outcome = Outcome('cancelled' if cancelled else 'workflow_failure', error) if error or cancelled else None
        self.recorder.repository.store.transition(execution_id, status, outcome=outcome)
