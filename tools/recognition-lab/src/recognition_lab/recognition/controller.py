"""Recognition requests and GUI-thread coordination of worker results."""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import CancelledError

from time import perf_counter
from typing import TYPE_CHECKING

from ..devices import device_for
from ..inspection.dense_inspection import DenseRequest, predict_dense, unavailable_reason
from .provenance import validation_errors
from .reporting import run_failures
from .results import CompleteRecognition, NumericFailure, RecognitionResult
from .state import CellRequest, cell_requirements, matches_cell

if TYPE_CHECKING:
    from ..app.operations import Operation, OperationController
    from .pipeline import Pipeline, Settings
    from .session import RecognitionSession


def _check_worker_interruption():
    from PySide6.QtCore import QThread
    if QThread.currentThread().isInterruptionRequested():
        raise CancelledError('Recognition interrupted')


def _device_errors(settings):
    try:
        device_for(settings.device)
    except (RuntimeError, ValueError) as exc:
        return [str(exc)]
    return []


def _has_grid(result):
    return result is not None and any(d.name == 'grid' for d in result.detections)


def _matches_numeric(value, image, result, index, model_id):
    return (value.source_image is image and value.source_result is result
            and value.detection_index == index and value.detection is result.detections[index]
            and value.model_id == model_id)


DENSE_PREVIEW_OPERATION = 'dense prediction preview'


class RecognitionController:
    """Run inference through the shared worker and publish accepted results on the GUI thread."""

    def __init__(self, session: RecognitionSession, pipeline: Pipeline, operations: OperationController,
                 *, settings: Callable[[], Settings], capture_in_progress: Callable[[], bool],
                 log_event: Callable, warn: Callable[[str, str], None],
                 before_replace: Callable[[], None], snapshot_changed: Callable[[], None],
                 derived_changed: Callable[[], None], status_changed: Callable[[], None],
                 show_prediction: Callable[[], None], record_result: Callable | None = None,
                 capture_reused: Callable | None = None,
                 clear_result_selection: Callable[[], None] | None = None,
                 dense_inspection_enabled: Callable[[], bool] = lambda: True):
        self.session = session
        self.pipeline = pipeline
        self.operations = operations
        self.settings = settings
        self.capture_in_progress = capture_in_progress
        self.log_event = log_event
        self.warn = warn
        self.derived_changed = derived_changed
        self.show_prediction = show_prediction
        self.dense_inspection_enabled = dense_inspection_enabled
        self.record_result = record_result or (lambda *args: None)
        self.capture_reused = capture_reused or (lambda *args: None)
        self.clear_result_selection = clear_result_selection or (lambda: None)
        self.before_replace = before_replace
        self.snapshot_changed = snapshot_changed
        self.status_changed = status_changed
        self._dense_request: DenseRequest | None = None
        self._dense_error: tuple[DenseRequest, str] | None = None
        session.selection.bind_cell_context(lambda: session.frame.image if session.frame is not None else None, pipeline)
        self._cell_request: CellRequest | None = None
        self._numeric_failure_handler: Callable[[str, str], None] | None = None

    def operation_finished(self):
        self._dense_request = None
        self._cell_request = None
        self._numeric_failure_handler = None

    def handle_failure(self, operation: Operation, error: str, details: str) -> bool:
        """Handle derived jobs after the operation's job and generation checks."""
        label, job = operation.label, operation.job
        if label not in ('dense inspection', DENSE_PREVIEW_OPERATION, 'numeric recognition', 'cell recognition'):
            return False
        selection = self.session.selection
        if label in ('dense inspection', DENSE_PREVIEW_OPERATION) and (
                self._dense_request is None or not self._dense_request.is_current(selection, self.pipeline)):
            self.log_event('warning', label, f'Obsolete observation failure ignored: {details}', job)
            return True

        if label == 'cell recognition' and not selection.cell_request_is_current(self._cell_request):
            if selection.discard_cell_request(self._cell_request):
                self.derived_changed()
            self.log_event('warning', label, f'Obsolete cell failure ignored: {details}', job)
            return True

        self.log_event('error', label, details, job)
        if label in ('dense inspection', DENSE_PREVIEW_OPERATION):
            self._dense_error = (self._dense_request, error)
            self.derived_changed()
            if label == DENSE_PREVIEW_OPERATION:
                return True
        if label == 'numeric recognition' and self._numeric_failure_handler is not None:
            self._numeric_failure_handler(error, details)
        if label == 'cell recognition':
            selection.fail_cells(self._cell_request.identity, error)
            self.derived_changed()
        self.warn(f'{label} failed', error)
        return True

    def _settings_errors(self, mode, settings):
        stage = {'yolo': 'detection', 'geometry': 'geometry', 'all': 'all'}[mode]
        if mode == 'all' and self.pipeline.phase is None:
            stage = 'detection'
        return list(validation_errors(settings, stage))

    def action_prerequisites(self, settings: Settings, idle: bool) -> dict[str, list[str]]:
        """Missing action requirements in tooltip order. Direct requests have their own guards."""
        busy = [] if idle else ['the current operation to finish']
        common = ([] if self.session.frame is not None else ['an image']) + busy
        detector = [] if self.pipeline.yolo is not None else ['the YOLO model']
        grids = [] if _has_grid(self.session.result) else ['detected grids']
        phase = [] if self.pipeline.phase is not None else ['the PhaseGridUNet model']
        device = _device_errors(settings) if settings.device != 'auto' else []
        return {
            'yolo': common + detector + self._settings_errors('yolo', settings) + device,
            'geometry': common + grids + phase + self._settings_errors('geometry', settings) + device,
            'all': common + detector + self._settings_errors('all', settings) + device,
            'cells': busy + self.cell_prerequisites(),
            'incremental_cells': busy + self.cell_prerequisites(incremental=True),
            'numeric': busy + self.numeric_prerequisites(),
        }

    def numeric_prerequisites(self):
        errors = []
        if self.session.frame is None:
            errors.append('an image')
        if self.pipeline.numeric is None:
            errors.append('a loaded numeric model')
        result = self.session.result
        provenance = None if result is None else result.detection_provenance
        if (self.pipeline.yolo is None or provenance is None or provenance.model_id is None
                or provenance.model_id != self.pipeline.yolo_id):
            errors.append('a current detection result')
        detection = self.session.selection.detection()
        if detection is None or detection.name not in ('mine_counter', 'timer'):
            errors.append('a selected numeric detection')
        return errors

    def cell_prerequisites(self, *, incremental=False):
        selection = self.session.selection
        grid = selection.snapshot.cell_grid(selection.geometry_id()) if selection.snapshot is not None else None
        image = self.session.frame.image if self.session.frame is not None else None
        errors = cell_requirements(image, self.session.result, grid, self.pipeline)
        if incremental:
            from cell_recognition.models.architecture import ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
            if getattr(getattr(self.pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_PROTO_ARCHITECTURE:
                return errors + ['incremental recognition is unsupported for ProtoNet']
            if (getattr(getattr(self.pipeline.cell, 'spec', None), 'architecture', None) == ADAPTIVE_SURFACE_FILM_ARCHITECTURE
                    and not self.pipeline.film_surface_context_enabled):
                return errors + ['incremental recognition is unavailable when FiLM surface board context is bypassed']
            result = selection.cell_result
            session = result.incremental_session if result is not None else None
            if session is None or session.loaded_model is not self.pipeline.cell:
                errors.append('full recognition first (Recognize cells)')
            if not selection.refresh_cells:
                errors.append('at least one selected cell')
        return errors

    def _start_recognition(self, fn, done, *, operation, configuration, reused_inputs=None, with_progress=False):
        # Keep existing lightweight operation test doubles usable.
        start = getattr(self.operations, 'start_recognition_worker', None)
        if start is None:
            self.operations.start_worker((lambda: fn(lambda *_: None)) if with_progress else fn, done, operation=operation)
        else:
            if reused_inputs is None:
                if with_progress:
                    start(fn, done, operation=operation, configuration=configuration, with_progress=True)
                else:
                    start(fn, done, operation=operation, configuration=configuration)
            else:
                start(fn, done, operation=operation, configuration=configuration, reused_inputs=reused_inputs)

    def _history_configuration(self, mode, *, settings=None, request=None, index=None, incremental=False, batch_policy=None):
        """Describe request values synchronously before the worker starts."""
        pipeline = self.pipeline
        models = {'all': ('yolo', 'phase', 'cell', 'numeric'), 'yolo': ('yolo',),
                  'geometry': ('yolo', 'phase'), 'cell': ('yolo', 'phase', 'cell'),
                  'numeric': ('yolo', 'numeric'), 'dense': ('phase',)}[mode]
        values = {'workflow': mode, 'models': {}}
        for key in models:
            identity = getattr(pipeline, key + '_identity', None)
            path = getattr(pipeline, key + '_path', None)
            values['models'][key] = {
                'id': getattr(pipeline, key + '_id', None),
                'path': str(path) if path is not None else None,
                'sha256': getattr(identity, 'sha256', None),
            }
        if settings is not None:
            if mode in ('all', 'yolo'):
                values['detection'] = {'device': settings.device, 'image_size': settings.imgsz,
                                       'confidence': settings.confidence}
            if mode in ('all', 'geometry'):
                values['geometry'] = {'device': settings.device, 'padding': settings.padding,
                                      'batch_size': settings.batch_size, 'inference_policy': settings.inference_policy}
        if mode in ('all', 'cell'):
            values['cell'] = {'requested_device': pipeline.cell_requested_device,
                              'film_surface_context_enabled': pipeline.film_surface_context_enabled}
            if mode == 'cell':
                values['cell']['incremental'] = incremental
                if incremental:
                    values['cell']['cells'] = request.cells
                    values['cell']['batch_policy'] = None if batch_policy is None else {
                        'mode': batch_policy.mode, 'buckets': batch_policy.buckets}
        if mode in ('all', 'numeric'):
            values['numeric'] = {'requested_device': pipeline.numeric_requested_device}
            if index is not None:
                values['numeric']['detection_index'] = index
        if mode == 'dense':
            values['dense'] = {'device': request.provenance.resolved_device,
                               'model_id': request.provenance.model_id,
                               'selection_kind': request.identity.kind,
                               'selection_index': request.identity.index,
                               'selection_subindex': request.identity.subindex}
        return values

    def run(self, mode):
        if self.operations.active:
            return
        if self.session.frame is None:
            self.warn('Recognition', 'Open or capture an image first')
            return
        image = self.session.frame.image
        settings = self.settings()
        previous = self.session.result
        if mode == 'geometry' and not _has_grid(previous):
            self.warn('Recognition', 'Run detection and obtain a grid first')
            return
        errors = self._settings_errors(mode, settings) + _device_errors(settings)
        if errors:
            self.warn('Invalid settings', '\n'.join(errors))
            return

        reused = self.capture_reused('detection') if mode == 'geometry' else None
        self.invalidate_cells()
        if mode in ('geometry', 'all') and previous is not None:
            self.accept_result(RecognitionResult(list(previous.detections), [], previous.detection_timings(),
                                                 previous.detection_provenance, None), geometry_update=True)
        pipeline = self.pipeline
        if mode == 'all':
            model_ids = pipeline.model_ids()
            numeric_id = pipeline.numeric_id
            self._start_recognition(
                lambda progress: pipeline.run_all(image, settings, model_ids, numeric_id, progress=progress, check_cancel=_check_worker_interruption),
                lambda outcome: self.publish_complete(outcome, image, model_ids, numeric_id),
                operation='all recognition', with_progress=True,
                configuration=lambda: self._history_configuration('all', settings=settings))
            return

        def action():
            start = perf_counter()
            if mode == 'yolo':
                result = pipeline.detect(image, settings)
            else:
                result = pipeline.geometry(image, previous, settings)
            result.timings['job wall ms'] = (perf_counter() - start) * 1000
            result.job_scope = mode
            return result

        def completed(result):
            self.accept_result(result, geometry_update=mode == 'geometry')
            self.record_result(getattr(self.operations, 'current_job', None), mode, result)

        self._start_recognition(
            action, completed,
            operation=f'{mode} recognition',
            configuration=lambda: self._history_configuration(mode, settings=settings), reused_inputs=reused)

    def dense_preview_failed(self):
        selection = self.session.selection
        return (self._dense_error is not None and selection.dense_prediction is None
                and self._dense_error[0].is_current(selection, self.pipeline)
                and not unavailable_reason(selection, self.pipeline))

    def dense_preview_status(self):
        """Return the message for the current selection, or None when a preview can start."""
        selection = self.session.selection
        if reason := unavailable_reason(selection, self.pipeline):
            return f'Prediction unavailable · {reason}'
        if selection.dense_prediction is not None:
            return ''
        if self.dense_preview_failed():
            return f'Prediction failed · {self._dense_error[1]}'
        if self._dense_request is not None and self._dense_request.is_current(selection, self.pipeline):
            return 'Loading prediction…'
        if self.operations.active or self.capture_in_progress():
            return 'Waiting to load prediction…'
        return None

    def request_dense_preview(self, *, retry=False):
        can_request = self.dense_preview_failed() if retry else self.dense_preview_status() is None
        if can_request:
            self._run_dense_inspection(automatic=True)

    def run_dense_inspection(self):
        self._run_dense_inspection(automatic=False)

    def _run_dense_inspection(self, *, automatic):
        if (not self.dense_inspection_enabled() or self.operations.active
                or self.capture_in_progress() or self._dense_request is not None):
            return
        selection = self.session.selection
        reason = unavailable_reason(selection, self.pipeline)
        if reason:
            self.warn('Inspect prediction', reason)
            return
        pipeline = self.pipeline
        selection.clear_dense()
        # Capture after invalidating any earlier inspection of this selection.
        request = DenseRequest.capture(selection, pipeline)
        self._dense_request = request
        self._dense_error = None
        operation = DENSE_PREVIEW_OPERATION if automatic else 'dense inspection'

        def completed(value):
            if value.request is not request or not request.is_current(selection, self.pipeline):
                self.log_event('info', operation, 'Obsolete observation or model; completion ignored', self.operations.current_job)
                return
            selection.dense_prediction = value
            if not automatic:
                self.record_result(getattr(self.operations, 'current_job', None), 'dense', value)
                self.show_prediction()
            self.derived_changed()
            self.log_event('info', operation,
                           f'Diagnostic re-inference: {value.duration_ms:.1f} ms; {value.payload_bytes} host bytes; '
                           f'load ID {request.provenance.model_id}; SHA-256 '
                           f'{request.provenance.checkpoint_sha256 or request.provenance.fingerprint_status}', self.operations.current_job)

        predict = lambda: predict_dense(pipeline, request)
        if automatic:
            self.operations.start_worker(predict, completed, operation=operation)
        else:
            self._start_recognition(predict, completed, operation=operation,
                                    configuration=lambda: self._history_configuration('dense', request=request))
        self.derived_changed()

    def run_incremental_cells(self):
        if self.capture_in_progress():
            return
        self._run_cells(incremental=True)

    def run_cells(self):
        self._run_cells(incremental=False)

    def _run_cells(self, *, incremental):
        if self.operations.active:
            return
        selection = self.session.selection
        errors = self.cell_prerequisites(incremental=incremental)
        if errors:
            if not selection.cell_results():
                selection.cell_notice = 'Cell recognition unavailable: ' + ', '.join(errors)
                self.derived_changed()
            self.warn('Cell recognition', 'Requires: ' + ', '.join(errors))
            return
        pipeline = self.pipeline
        batch_policy = pipeline.cell_batch_policy if incremental else None
        request = selection.begin_cells(incremental=incremental)
        reused = self.capture_reused('detection', 'geometry') if not incremental else None
        self._cell_request = request
        self.derived_changed()

        def completed(value):
            if not selection.cell_request_is_current(request):
                if selection.discard_cell_request(request):
                    self.derived_changed()
                self.log_event('info', 'cell recognition', 'Obsolete completion ignored', self.operations.current_job)
                return
            if not selection.publish_cell_result(request.identity, value):
                selection.fail_cells(request.identity, 'Result identity mismatch.')
                self.log_event('error', 'cell recognition', 'Cell result identity mismatch; completion ignored',
                               self.operations.current_job)
            else:
                if incremental and selection.geometry_id() == request.identity:
                    selection.restore_refresh_cells(request.cells)
                self.record_result(getattr(self.operations, 'current_job', None), 'cell', value)
            self.derived_changed()

        def action():
            if incremental:
                return pipeline.recognize_cells(request.image, request.result, request.grid,
                                                session=request.incremental_session, cells=request.cells,
                                                batch_policy=batch_policy)
            return pipeline.recognize_cells(request.image, request.result, request.grid)

        self._start_recognition(action, completed, operation='cell recognition',
                                configuration=lambda: self._history_configuration('cell', request=request,
                                    incremental=incremental, batch_policy=batch_policy), reused_inputs=reused)

    def run_numeric(self):
        if self.operations.active or self.capture_in_progress():
            return
        selection = self.session.selection
        errors = self.numeric_prerequisites()
        if errors:
            self.warn('Numeric recognition', 'Requires: ' + ', '.join(errors))
            return
        image, result = self.session.frame.image, self.session.result
        index = selection.detection_index()
        detection = result.detections[index]
        selected = selection.selected
        revision = selection.numeric_revision
        selection_revision = selection.selection_revision
        pipeline = self.pipeline
        model_id = pipeline.numeric_id
        detection_model_id = pipeline.yolo_id

        def current():
            return (selection.numeric_revision == revision and self.session.frame is not None
                    and selection.selection_revision == selection_revision
                    and self.session.frame.image is image and self.session.result is result
                    and selection.selected == selected and selection.detection_index() == index
                    and 0 <= index < len(result.detections) and result.detections[index] is detection
                    and pipeline.numeric_id == model_id and pipeline.yolo_id == detection_model_id
                    and not self.numeric_prerequisites())

        def failed(error, details):
            if current():
                selection.numeric_results[index] = NumericFailure(detection, error, details)
                self.derived_changed()

        self._numeric_failure_handler = failed

        def completed(value):
            if not current() or not _matches_numeric(value, image, result, index, model_id):
                self.log_event('info', 'numeric recognition', 'Obsolete completion ignored', self.operations.current_job)
                return
            selection.numeric_results[index] = value
            selection.numeric_status = 'completed'
            self.record_result(getattr(self.operations, 'current_job', None), 'numeric', value)
            self.derived_changed()

        self._start_recognition(lambda: pipeline.recognize_numeric(image, result, index), completed,
                                operation='numeric recognition',
                                configuration=lambda: self._history_configuration('numeric', index=index),
                                reused_inputs=self.capture_reused('detection'))

    def invalidate_cells(self):
        self.session.selection.clear_cells()
        self.derived_changed()

    def model_changed(self, outcome):
        if outcome.changed:
            self.invalidate_model_results(outcome.key)

    def invalidate_model_results(self, key):
        selection = self.session.selection
        if key == 'phase':
            selection.clear_dense()
        if key in ('numeric', 'yolo'):
            selection.clear_numeric()
        if key != 'numeric':
            self.invalidate_cells()
        else:
            self.derived_changed()

    def models_unloaded(self):
        self.session.selection.replace(None)
        self.snapshot_changed()

    def _can_publish_complete(self, outcome, image, model_ids, numeric_id):
        # Validate the entire outcome before replacing even the upstream snapshot.
        if (self.session.frame is None or self.session.frame.image is not image or self.pipeline.model_ids() != model_ids
                or self.pipeline.numeric_id != numeric_id
                or (outcome.result.detection_provenance is not None
                    and outcome.result.detection_provenance.model_id != model_ids[0])
                or (outcome.result.geometry_provenance is not None and not self.pipeline.geometry_is_current(outcome.result))):
            self.log_event('warning', 'all recognition', 'Obsolete model or frame identity; completion ignored',
                           self.operations.current_job)
            return False
        cells, errors = outcome.cell_results, outcome.cell_errors
        eligible = {grid.detection_index: grid for grid in outcome.result.grids
                    if type(grid.detection_index) is int
                    and 0 <= grid.detection_index < len(outcome.result.detections)
                    and outcome.result.detections[grid.detection_index].name == 'grid'
                    and grid.accepted_geometry is not None}
        indices = set(cells) | set(errors)
        expected_status = ('no_model' if model_ids[2] is None else
                           'no_geometry' if not eligible else
                           'failed' if errors else 'completed')
        invalid = (outcome.cell_status != expected_status or bool(set(cells) & set(errors))
                   or (bool(errors) and (outcome.error, outcome.error_details) != next(iter(errors.values())))
                   or (not errors and (outcome.error is not None or outcome.error_details is not None))
                   or (indices != set(eligible) if expected_status in ('completed', 'failed') else bool(indices))
                   or any(type(index) is not int or index not in eligible or cell.grid is not eligible[index]
                          or not matches_cell(cell, image, outcome.result, eligible[index], self.pipeline)
                          for index, cell in cells.items())
                   or any(type(index) is not int or index not in eligible or not isinstance(value, tuple)
                          or len(value) != 2 or not all(isinstance(x, str) for x in value)
                          for index, value in errors.items()))
        if invalid:
            self.log_event('error', 'all recognition', 'Cell result identity mismatch; completion ignored', self.operations.current_job)
            return False
        for index, value in outcome.numeric_results.items():
            if (type(index) is not int or not 0 <= index < len(outcome.result.detections)
                    or not _matches_numeric(value, image, outcome.result, index, numeric_id)):
                self.log_event('error', 'all recognition', 'Numeric result identity mismatch; completion ignored',
                               self.operations.current_job)
                return False
        return True

    def publish_complete(self, outcome: CompleteRecognition, image, model_ids, numeric_id=None):
        if not self._can_publish_complete(outcome, image, model_ids, numeric_id):
            return
        cell = outcome.cell
        failures = run_failures(outcome, include_cells=True)
        reset_to_overview = (outcome.cell_status == 'completed' and not failures
                             and outcome.geometry_error is None and not outcome.numeric_errors)
        self.accept_result(outcome.result, selected_grid=cell.grid if cell is not None else None,
                           clear_selection=reset_to_overview)
        selection = self.session.selection
        selection.numeric_results.update(outcome.numeric_results)
        selection.numeric_status = outcome.numeric_status
        for index, (error, details) in outcome.numeric_errors.items():
            selection.numeric_results[index] = NumericFailure(outcome.result.detections[index], error, details)
            self.log_event('error', 'numeric recognition', f'Detection {index}: {error}\n{details}', self.operations.current_job)
        if outcome.geometry_error:
            self.log_event('error', 'geometry recognition', outcome.geometry_error_details or outcome.geometry_error,
                           self.operations.current_job)
        cells = outcome.cell_results
        for value in cells.values():
            selection.publish_cell_result(selection.snapshot.id_for_grid(value.grid), value)
        for index, (error, details) in outcome.cell_errors.items():
            grid = next((g for g in outcome.result.grids if g.detection_index == index), None)
            if grid is not None:
                selection.fail_cells(selection.snapshot.id_for_grid(grid), error)
            self.log_event('error', 'cell recognition', f'Grid {index + 1}: {error}\n{details}', self.operations.current_job)
        self.record_result(getattr(self.operations, 'current_job', None), 'all', outcome)
        if failures:
            grid_names = ', '.join(f'Grid {index + 1}' for index in outcome.cell_errors)
            notice = 'Run All: ' + (grid_names + ': ' if grid_names else '') + '; '.join(failures)
            if not cells:
                selection.cell_notice = notice
        elif not cells:
            messages = {'no_model': 'Cell recognition skipped: no cell model loaded.',
                        'no_geometry': 'Cell recognition skipped: no accepted grid geometry.',
                        'failed': f'Cell recognition failed: {outcome.error}'}
            selection.cell_notice = messages.get(outcome.cell_status, '')
        if not cells and not outcome.cell_errors:
            self.log_event('error' if outcome.cell_status == 'failed' else 'info', 'cell recognition',
                           outcome.error_details or selection.cell_notice, self.operations.current_job)
        # A fully successful Run All returns to the overview. Partial or skipped
        # recognition keeps its existing inspection behavior.
        if reset_to_overview:
            selection.select(None)
            self.clear_result_selection()
        self.derived_changed()
        if failures and cells:
            selection.cell_notice = notice
            self.status_changed()

    def accept_result(self, result: RecognitionResult, *, geometry_update=False, selected_grid=None,
                      clear_selection=False):
        self.before_replace()
        selection = self.session.selection
        selection.replace(result, geometry_update=geometry_update, fallback_to_first_grid=True)
        if clear_selection:
            selection.select(None)
            self.clear_result_selection()
        elif selected_grid is not None:
            identity = selection.snapshot.id_for_grid(selected_grid)
            if identity is not None:
                selection.select(identity)
        self.snapshot_changed()
