"""One guarded gameplay cycle, coordinating GUI capture and worker inference."""
from contextlib import contextmanager
from dataclasses import replace
import sys
from threading import Lock, get_ident
from time import perf_counter, perf_counter_ns

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from ..capture.screen import capture_monitor
from ..gameplay_execution import GameplayExecutor
from ..history.gameplay import GameplayExecutionRecorder
from ..gameplay_readiness import bound_gameplay_readiness
from ..solver_controller import _analyze_request
from ..solver_adapter import board_from_recognition
from ..recognition.results import validate_region
from .macos_game_activation import MacGameActivation


_TIMING_LABELS = (
    ('activation', 'Game activation'),
    ('capture', 'Screen capture'),
    ('mouse', 'Mouse execution'),
    ('waiting', 'Scheduled waiting'),
    ('final_capture', 'Final recapture'),
    ('final_recognition', 'Final recognition'),
    ('final_analysis', 'Final solver analysis'),
)


class GameplayTimings:
    """Per-cycle wall times; worker and GUI intervals may overlap."""
    def __init__(self):
        self.started = perf_counter()
        self._lock = Lock()
        self._counts = {key: 0 for key, _ in _TIMING_LABELS}
        self._durations = dict.fromkeys(self._counts, 0.0)
        self._running = {}
        self._measurements = {}

    @contextmanager
    def occurrence(self, stage):
        start = perf_counter_ns()
        try:
            yield
        finally:
            with self._lock:
                self._measurements[stage] = (start, perf_counter_ns(), get_ident())

    def measurement(self, stage):
        with self._lock:
            return self._measurements.get(stage)

    def begin(self, key):
        token = object()
        with self._lock:
            self._counts[key] += 1
            self._running[token] = (key, perf_counter())
        return token

    def end(self, token):
        with self._lock:
            interval = self._running.pop(token, None)
            if interval is not None:
                key, start = interval
                self._durations[key] += perf_counter() - start

    @contextmanager
    def measure(self, key):
        token = self.begin(key)
        try:
            yield
        finally:
            self.end(token)

    def snapshot(self):
        with self._lock:
            now = perf_counter()
            durations = self._durations.copy()
            for key, start in self._running.values():
                durations[key] += now - start
            return self._counts.copy(), durations, now - self.started


def _timed_call(timings, key, fn):
    with timings.measure(key):
        return fn()


def _requires_game_activation():
    return sys.platform == 'darwin'


class GameplayController:
    def __init__(self, window):
        self.window = window
        self.history = GameplayExecutionRecorder(window.history_recorder, window.log_event)
        self.active = False
        self._serial = 0
        self._stage = None
        self._outcome = None
        self._error = None
        self._mine_count = None
        self._invalidated = False
        self.mouse = None  # Optional injectable backend; production executor imports lazily.

    def _record_history(self, method, *args):
        try:
            getattr(self.history, method)(*args)
        except Exception as exc:
            self.window.log_event('error', 'history', f'Gameplay recording failed: {type(exc).__name__}: {exc}', None)

    def refresh_prerequisites(self):
        w = self.window
        errors = []
        if self.active or w.operations.active or w.capture_in_progress:
            errors.append('the current operation or capture to finish')
        if w.pipeline.cell is None:
            errors.append('a loaded cell model')
        frame = w.session.frame
        if frame is None or frame.capture is None:
            errors.append('capture provenance')
            return errors
        try:
            w.session.validate_refresh_frame(frame)
            capture = frame.capture
            monitor = capture_monitor(capture)
            if capture.backend == 'MSS':
                x, y, width, height = capture.monitor
            else:
                geometry = monitor.geometry()
                x, y, width, height = geometry.x(), geometry.y(), geometry.width(), geometry.height()
            rx, ry, rw, rh = validate_region(capture.region, width, height)
            mapping = frame.mapping
            if (mapping.origin_x, mapping.origin_y, mapping.logical_width, mapping.logical_height) != (x + rx, y + ry, rw, rh):
                raise ValueError('Capture mapping does not match provenance')
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            errors.append(str(exc) or 'valid capture provenance and compatible geometry')
        return errors

    def start(self):
        w = self.window
        if self.active:
            return
        decision = w.solver_controller.current_result
        frame = w.session.frame
        auto_flag = w.solver_dashboard.auto_flag.isChecked()
        errors, plan = bound_gameplay_readiness(w.session, decision, w.pipeline,
                                                busy=w.operations.active or w.capture_in_progress,
                                                auto_flag=auto_flag)
        try:
            primary = w.verified_primary_mapping()
            if errors:
                raise ValueError(', '.join(errors))
            if w.session.frame is not frame or w.solver_controller.current_result is not decision:
                raise ValueError('Gameplay request became obsolete')
            recognition = decision.request.recognition
            executor = GameplayExecutor(plan, recognition.board, frame.mapping, primary, mouse=self.mouse,
                                        hold_ms=w.solver_dashboard.mouse_hold.value(),
                                        pre_click_ms=w.solver_dashboard.pre_click_delay.value())
            mouse = self.mouse
            if mouse is None:
                import pyautogui
                mouse = pyautogui
            cursor_position = tuple(mouse.position())
        except Exception as exc:
            QMessageBox.warning(w, 'Play next step', str(exc))
            return
        self._begin(frame, executor, mouse, cursor_position, decision=decision, plan=plan, auto_flag=auto_flag)
        self.initial_delay = w.solver_dashboard.initial_delay.value()
        self._game_activation = None
        if _requires_game_activation():
            self._schedule(self._activate_game)
        else:
            self._schedule(self._execute_batch, self.initial_delay)

    def start_refresh(self):
        errors = self.refresh_prerequisites()
        if errors:
            QMessageBox.warning(self.window, 'Recapture and analyze', 'Requires: ' + ', '.join(errors))
            return
        mouse = self.mouse
        cursor_position = None
        try:
            if mouse is None:
                import pyautogui
                mouse = pyautogui
            cursor_position = tuple(mouse.position())
        except Exception:
            mouse = None
        self._begin(self.window.session.frame, None, mouse, cursor_position)
        self._schedule(self._refresh, self.capture_delay)

    def _begin(self, frame, executor, mouse, cursor_position, *, decision=None, plan=None, auto_flag=None):
        w = self.window
        self.timings = GameplayTimings()
        if executor is not None:
            timings = self.timings
            executor.measure_action = lambda: timings.measure('mouse')
        self._serial += 1
        self.active = True
        self._stage = None
        self._activation_timing = None
        self._waiting = None
        self._outcome = self._error = None
        self._mine_count = None
        self._invalidated = False
        self.executor = executor
        self._decision = decision
        self.auto_flag = auto_flag
        self._cursor_mouse = mouse
        self._cursor_position = cursor_position
        self.capture_delay = w.solver_dashboard.capture_delay.value()
        self.frame = frame
        self.result = w.session.result
        self.grid = w.session.selection.grid()
        self.generation = w.session.generation
        self.identity = w.session.selection.geometry_id()
        self.selection_revision = w.session.selection.selection_revision
        self.cell_version = w.session.selection.cell_version(self.identity)
        self.model_ids = w.pipeline.model_ids()
        self.cell_model = w.pipeline.cell
        self.film_context = w.pipeline.film_surface_context_enabled
        self.recognition_settings = w.settings()
        self.solver_settings = w.solver_controller.settings()
        self.solver_revision = w.solver_controller.revision
        self.selected_cell = w.session.selection.selected_cell
        self.panel_visible, self.overlay_visible = w.isVisible(), w.overlay.isVisible()
        self.configuration_visible = w.configuration_dialog.isVisible()
        self._record_history('started', self, decision, plan)
        w.capture_in_progress = True
        w.overlay.hide()
        w.configuration_dialog.hide()
        w.hide()
        w.setEnabled(False)
        w.update_action_states()

    def _current(self):
        w = self.window
        return (self.active and w.session.generation == self.generation
                and w.session.frame is self.frame and w.session.result is self.result
                and w.session.selection.geometry_id() == self.identity
                and w.session.selection.selection_revision == self.selection_revision
                and w.session.selection.cell_version(self.identity) == self.cell_version
                and w.pipeline.model_ids() == self.model_ids and w.pipeline.cell is self.cell_model
                and w.pipeline.film_surface_context_enabled == self.film_context
                and w.settings() == self.recognition_settings
                and w.solver_controller.revision == self.solver_revision
                and w.solver_controller.settings() == self.solver_settings
                and (self._decision is None or w.solver_controller._current(self._decision.request))
                and (self.executor is None or w.solver_dashboard.auto_flag.isChecked() == self.auto_flag))

    def _schedule(self, fn, delay=0):
        serial = self._serial
        timings = self.timings
        waiting = self._waiting = timings.begin('waiting')
        def run():
            timings.end(waiting)
            if not self.active or serial != self._serial:
                return
            self._waiting = None
            if not self._current():
                self._finish('Gameplay request became obsolete')
                return
            try:
                fn()
            except Exception as exc:
                self._finish(f'{type(exc).__name__}: {exc}')
        QTimer.singleShot(delay, run)

    def _activate_game(self):
        self._activation_timing = self.timings.begin('activation')
        self._game_activation = MacGameActivation(self.frame, self.grid, self.executor)
        self._game_activation.start()
        self._focus_checks_remaining = 20
        self._check_game_activation()

    def _check_game_activation(self):
        if self._game_activation.confirmed():
            self.timings.end(self._activation_timing)
            self._schedule(self._execute_batch, self.initial_delay)
            return
        self._focus_checks_remaining -= 1
        if self._focus_checks_remaining <= 0:
            raise ValueError('Game application did not become frontmost')
        self._schedule(self._check_game_activation, 50)

    def _capture(self):
        p = self.frame.capture
        with self.timings.measure('capture'):
            frame = self.window._acquire_screen(p.backend, capture_monitor(p), p.region, p.high_resolution)
        provenance = replace(p, reuse_mss=frame.capture is not None and frame.capture.reuse_mss)
        return frame if frame.capture == provenance else replace(frame, capture=provenance)

    def _execute_batch(self):
        if self.window.operations.active:
            raise RuntimeError('Another operation is active')
        self.window.verified_primary_mapping()
        if self._game_activation is not None and not self._game_activation.confirmed():
            raise ValueError('Game application is no longer frontmost')
        self._decision = None
        self._invalidate()
        self._start_worker('batch', self.executor.execute)

    def _start_worker(self, stage, work, timing_key=None):
        operations = self.window.operations
        if operations.active:
            raise RuntimeError('Another operation is active')
        self._start_stage(stage)
        serial, timings = self._serial, self.timings

        def compute():
            with timings.occurrence(stage):
                if timing_key is None:
                    return work()
                return _timed_call(timings, timing_key, work)

        def accept(value):
            if serial == self._serial and self._current():
                self._outcome = value

        operations.start_worker(compute, accept, operation=f'gameplay {stage}')

    def _start_stage(self, stage):
        self._stage = stage
        self._outcome = None
        self._record_history('stage_started', stage)

    def _complete_stage(self):
        self._record_history('stage_finished', self.timings.measurement(self._stage))
        self._stage = self._outcome = None

    def handle_failure(self, operation, error, details):
        if operation.label not in ('gameplay batch', 'gameplay recognition', 'gameplay analysis'):
            return False
        self._error = error
        return True

    def operation_finished(self):
        if not self.active or self._stage not in ('batch', 'recognition', 'analysis'):
            return
        if not self._current():
            self._finish('Gameplay request became obsolete')
            return
        if self._error is not None or self._outcome is None:
            self._finish(self._error or 'Gameplay worker did not produce a current result')
            return
        stage, value = self._stage, self._outcome
        if stage == 'batch':
            self._record_history('batch_result', value)
            if value.error or value.cancelled:
                self._finish(value.error or 'Gameplay cancelled', cancelled=value.cancelled)
            else:
                self._complete_stage()
                self._schedule(self._refresh, self.capture_delay)
        elif stage == 'recognition':
            self._schedule(lambda: self._accept_recognition(value))
        elif stage == 'analysis':
            self._schedule(lambda: self._accept_analysis(value))

    def _invalidate(self):
        if not self._invalidated:
            self._mine_count = self.window.session.selected_mine_count()
            self._invalidated = True
            self.window.session.selection.clear_cells()
            self.cell_version = self.window.session.selection.cell_version(self.identity)
            self.window.solver_controller._results.clear()
            self.window.refresh_selection()

    def _refresh(self):
        self._invalidate()
        self._start_stage('recapture')
        with self.timings.occurrence('recapture'), self.timings.measure('final_capture'):
            frame = self._capture()
        self._record_history('recaptured', frame)
        if frame.size != self.frame.size or frame.mapping != self.frame.mapping:
            raise ValueError('Refresh capture dimensions or mapping changed')
        w = self.window
        self._record_history('bind_reused', w.recognition_history, self.identity, self.generation, self.grid)
        w.session.refresh_frame(frame, mine_count=self._mine_count, before_replace=w.overlay.hide)
        self._record_history('accept_recapture', frame, w.recognition_history, w.session.result)
        w.session.selection._pending_inspected_cell = self.selected_cell
        self.frame, self.result = frame, w.session.result
        self.grid = w.session.selection.grid()
        self.generation = w.session.generation
        self.identity = w.session.selection.geometry_id()
        self.selection_revision = w.session.selection.selection_revision
        self.cell_version = w.session.selection.cell_version(self.identity)
        w.result_tree_controller.rebuild()
        w.refresh_selection()
        self._complete_stage()
        result, grid = self.result, self.grid
        self._start_worker('recognition', lambda: w.pipeline.recognize_cells(frame.image, result, grid),
                           'final_recognition')

    def _accept_recognition(self, value):
        w = self.window
        board_from_recognition(value.board)
        if not w.session.selection.publish_cell_result(self.identity, value):
            raise ValueError('Refreshed recognition is obsolete')
        self.cell_version = w.session.selection.cell_version(self.identity)
        self._record_history('recognition', value, self.identity, self.generation, w.recognition_history)
        self._complete_stage()
        request = w.solver_controller.make_request(self.identity, value)
        self._solver_request = request
        self._start_worker('analysis', lambda: _analyze_request(request), 'final_analysis')

    def _accept_analysis(self, value):
        w = self.window
        if value.request is not self._solver_request or not w.solver_controller._current(value.request):
            raise ValueError('Refreshed solver analysis is obsolete')
        w.solver_controller._results[self.identity] = value
        self._record_history('analysis', value)
        self._complete_stage()
        w.refresh_selection()
        self._finish(None)

    def cancel(self):
        if self.active:
            if self.executor is not None:
                self.executor.cancel()
            if self._stage != 'batch' or not self.window.operations.active:
                self._finish('Gameplay cancelled', cancelled=True)

    def _finish(self, error, *, cancelled=False):
        w = self.window
        if not self.active:
            return
        self.active = False
        self._serial += 1
        self.timings.end(self._waiting)
        self.timings.end(self._activation_timing)
        counts, durations, total = self.timings.snapshot()
        report = self.executor.report if self.executor is not None else None
        outcome = 'completed' if error is None else ('cancelled' if cancelled or (report is not None and report.cancelled) else f'failed: {error}')
        summary = '; '.join(f'{label}: {counts[key]} / {durations[key] * 1000:.1f} ms'
                            for key, label in _TIMING_LABELS)
        actions = (f'actions: {len(report.completed)} completed, {len(report.skipped)} skipped, '
                   f'{len(self.executor.actions)} planned; ' if report is not None else '')
        timing_summary = (f'{summary}; total: 1 / {total * 1000:.1f} ms; '
                          'stage durations may overlap; screen capture includes final recapture')
        self._record_history('finished', report, error, cancelled or (report is not None and report.cancelled),
                             self.timings.measurement(self._stage), timing_summary)
        w.log_event('info' if error is None else 'warning', 'gameplay',
                    f'{outcome}; {actions}{timing_summary}')
        if error and self.window.session.frame is self.frame and self.window.session.selection.geometry_id() == self.identity:
            self._invalidate()
        self._mine_count = None
        self._decision = None
        self._solver_request = None
        self._outcome = None
        self.result = None
        w.capture_in_progress = False
        w.setEnabled(True)
        if self.panel_visible:
            w.show()
        if self.configuration_visible:
            w.configuration_dialog.show()
        if self.panel_visible:
            w.raise_()
            w.activateWindow()
        if self._cursor_mouse is not None:
            try:
                self._cursor_mouse.moveTo(*self._cursor_position, duration=0, _pause=False)
            except Exception as exc:
                w.log_event('warning', 'gameplay', f'Cursor restoration failed: {type(exc).__name__}: {exc}')
        if self.overlay_visible:
            w.overlay.show()
        w.refresh_selection()
        if error:
            QMessageBox.warning(w, 'Play next step failed', error)
        else:
            w.statusBar().showMessage('Gameplay step complete')
