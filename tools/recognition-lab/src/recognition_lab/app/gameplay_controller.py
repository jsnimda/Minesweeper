"""One guarded gameplay cycle, coordinating GUI capture and worker inference."""
from math import ceil, floor

import numpy as np
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

from ..gameplay_execution import GameplayExecutor
from ..gameplay_readiness import gameplay_readiness
from ..gameplay_verification import GameplayVerifier
from ..solver_controller import SolverRequest, _analyze_request
from ..solver_adapter import board_from_recognition


class GameplayController:
    def __init__(self, window):
        self.window = window
        self.active = False
        self._serial = 0
        self._stage = None
        self._outcome = None
        self._error = None
        self._invalidated = False
        self.mouse = None  # Optional injectable backend; production executor imports lazily.

    def start(self):
        w = self.window
        if self.active:
            return
        errors, plan = gameplay_readiness(w.session, w.solver_controller, w.pipeline,
                                          busy=w.operations.active or w.capture_in_progress)
        try:
            primary = w.verified_primary_mapping()
            if errors:
                raise ValueError(', '.join(errors))
            frame = w.session.frame
            solver_result = w.solver_controller.current_result
            recognition = solver_result.request.recognition
            executor = GameplayExecutor(plan, recognition.board, frame.mapping, primary, mouse=self.mouse)
            verifier = GameplayVerifier(executor, frame, recognition)
        except Exception as exc:
            QMessageBox.warning(w, 'Play next step', str(exc))
            return
        self._serial += 1
        self.active = True
        self._stage = None
        self._outcome = self._error = None
        self._invalidated = False
        self.executor, self.verifier = executor, verifier
        self.frame = frame
        self.result = recognition.source_result
        self.grid = recognition.grid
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
        w.capture_in_progress = True
        w.overlay.hide()
        w.configuration_dialog.hide()
        w.hide()
        w.setEnabled(False)
        w.update_action_states()
        self._schedule(self._capture_observation, 250)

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
                and w.solver_controller.settings() == self.solver_settings)

    def _schedule(self, fn, delay=0):
        serial = self._serial
        def run():
            if not self.active or serial != self._serial:
                return
            if not self._current():
                self._finish('Gameplay request became obsolete')
                return
            try:
                fn()
            except Exception as exc:
                self._finish(f'{type(exc).__name__}: {exc}')
        QTimer.singleShot(delay, run)

    def _capture(self):
        from . import main_window
        p = self.frame.capture
        frame = main_window.capture_frame(p.backend, p.monitor, p.region, p.high_resolution)
        frame.capture = p
        return frame

    def _capture_observation(self):
        if self.window.operations.active:
            raise RuntimeError('Another operation is active')
        self.request = self.executor.observation_request
        self.observation = self._capture()
        self._stage = 'observation'
        self._outcome = None
        self.window.operations.start_worker(
            lambda: self.window.pipeline.recognize_cells(self.observation.image, self.result, self.grid),
            lambda value: self._accept_worker(value), operation='gameplay verification')

    def _accept_worker(self, value):
        if self._current():
            self._outcome = value

    def handle_failure(self, operation, error, details):
        if operation.label not in ('gameplay verification', 'gameplay recognition', 'gameplay analysis'):
            return False
        self._error = error
        return True

    def operation_finished(self):
        if not self.active or self._stage is None:
            return
        if not self._current():
            self._finish('Gameplay request became obsolete')
            return
        if self._error is not None or self._outcome is None:
            self._finish(self._error or 'Gameplay worker did not produce a current result')
            return
        stage, value = self._stage, self._outcome
        self._stage = self._outcome = None
        if stage == 'observation':
            self._schedule(lambda: self._accept_observation(value))
        elif stage == 'recognition':
            self._schedule(lambda: self._accept_recognition(value))
        elif stage == 'analysis':
            self._schedule(lambda: self._accept_analysis(value))

    def _invalidate(self):
        if not self._invalidated:
            self._invalidated = True
            self.window.session.selection.clear_cells()
            self.cell_version = self.window.session.selection.cell_version(self.identity)
            self.window.solver_controller._results.clear()
            self.window.refresh_selection()

    def _accept_observation(self, value):
        request = self.request
        if request is not self.executor.observation_request:
            raise ValueError('Obsolete observation')
        state = self.verifier.verify(request, self.observation, value)
        if request.phase == 'before':
            # Check again immediately before any possible click, then invalidate
            # even if the executor subsequently skips or rejects this target.
            self.window.verified_primary_mapping()
            self._invalidate()
        report = self.executor.observe(request, state, compatible=True)
        if report.error or report.cancelled:
            self._finish(report.error or 'Gameplay cancelled')
        elif report.finished:
            self._schedule(self._refresh, 250)
        else:
            self._schedule(self._capture_observation, 200 if request.phase == 'before' else 0)

    def _refresh(self):
        frame = self._capture()
        x, y = self.verifier.x, self.verifier.y
        left, top, right, bottom = floor(x[0]), floor(y[0]), ceil(x[-1]), ceil(y[-1])
        if (frame.size != self.frame.size or frame.mapping != self.frame.mapping
                or not np.array_equal(frame.image[top:bottom, left:right],
                                      self.verifier._image[top:bottom, left:right])):
            raise ValueError('Board changed after the final verified observation')
        w = self.window
        w.session.refresh_frame(frame, before_replace=w.overlay.hide)
        w.session.selection._pending_inspected_cell = self.selected_cell
        self.frame, self.result = frame, w.session.result
        self.grid = w.session.selection.grid()
        self.generation = w.session.generation
        self.identity = w.session.selection.geometry_id()
        self.selection_revision = w.session.selection.selection_revision
        self.cell_version = w.session.selection.cell_version(self.identity)
        w.result_tree_controller.rebuild()
        w.refresh_selection()
        self._stage = 'recognition'
        w.operations.start_worker(lambda: w.pipeline.recognize_cells(frame.image, self.result, self.grid),
                                  self._accept_worker, operation='gameplay recognition')

    def _accept_recognition(self, value):
        w = self.window
        board_from_recognition(value.board, self.solver_settings.total_mines)
        if not w.session.selection.publish_cell_result(self.identity, value):
            raise ValueError('Refreshed recognition is obsolete')
        self.cell_version = w.session.selection.cell_version(self.identity)
        self._recognition = value
        request = SolverRequest(self.identity, value, self.generation, w.solver_controller.revision,
                                w.session.selection.cell_version(self.identity), self.solver_settings)
        self._solver_request = request
        self._stage = 'analysis'
        w.operations.start_worker(lambda: _analyze_request(request), self._accept_worker,
                                  operation='gameplay analysis')

    def _accept_analysis(self, value):
        w = self.window
        if value.request is not self._solver_request or not w.solver_controller._current(value.request):
            raise ValueError('Refreshed solver analysis is obsolete')
        w.solver_controller._results[self.identity] = value
        w.refresh_selection()
        self._finish(None)

    def cancel(self):
        if self.active:
            self.executor.cancel()
            self._finish('Gameplay cancelled')

    def _finish(self, error):
        w = self.window
        if not self.active:
            return
        self.active = False
        self._serial += 1
        if error and self.window.session.frame is self.frame and self.window.session.selection.geometry_id() == self.identity:
            self._invalidate()
        w.capture_in_progress = False
        w.setEnabled(True)
        if self.panel_visible:
            w.show()
        if self.configuration_visible:
            w.configuration_dialog.show()
        if self.overlay_visible:
            w.overlay.show()
        w.refresh_selection()
        if error:
            QMessageBox.warning(w, 'Play next step failed', error)
        else:
            w.statusBar().showMessage('Gameplay step complete')
