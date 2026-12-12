"""Recognition requests and GUI-thread coordination of worker results."""
from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import TYPE_CHECKING

from ..devices import device_for
from ..inspection.dense_inspection import DenseRequest, predict_dense, unavailable_reason
from .provenance import validation_errors
from .reporting import run_failures
from .results import CellRecognition, CompleteRecognition, NumericFailure, RecognitionResult

if TYPE_CHECKING:
    from ..app.operations import Operation, OperationController
    from .pipeline import Pipeline, Settings
    from .session import RecognitionSession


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


class RecognitionController:
    """Run inference through the shared worker and publish accepted results on the GUI thread."""

    def __init__(self, session: RecognitionSession, pipeline: Pipeline, operations: OperationController,
                 *, settings: Callable[[], Settings], capture_in_progress: Callable[[], bool],
                 log_event: Callable, warn: Callable[[str, str], None],
                 before_replace: Callable[[], None], snapshot_changed: Callable[[], None],
                 derived_changed: Callable[[], None], status_changed: Callable[[], None],
                 show_prediction: Callable[[], None]):
        self.session = session
        self.pipeline = pipeline
        self.operations = operations
        self.settings = settings
        self.capture_in_progress = capture_in_progress
        self.log_event = log_event
        self.warn = warn
        self.derived_changed = derived_changed
        self.show_prediction = show_prediction
        self.before_replace = before_replace
        self.snapshot_changed = snapshot_changed
        self.status_changed = status_changed
        self._dense_request: DenseRequest | None = None
        self._cell_job_revision: int | None = None
        self._numeric_failure_handler: Callable[[str, str], None] | None = None

    def operation_finished(self):
        self._dense_request = None
        self._cell_job_revision = None
        self._numeric_failure_handler = None

    def handle_failure(self, operation: Operation, error: str, details: str) -> bool:
        """Handle derived jobs after the operation's job and generation checks."""
        label, job = operation.label, operation.job
        if label not in ('dense inspection', 'numeric recognition', 'cell recognition'):
            return False
        selection = self.session.selection
        if label == 'dense inspection' and (
                self._dense_request is None or not self._dense_request.is_current(selection, self.pipeline)):
            self.log_event('warning', label, f'Obsolete observation failure ignored: {details}', job)
            return True

        self.log_event('error', label, details, job)
        if label == 'numeric recognition' and self._numeric_failure_handler is not None:
            self._numeric_failure_handler(error, details)
        if label == 'cell recognition' and selection.cell_revision == self._cell_job_revision:
            selection.cell_status = f'Cell recognition failed: {error}'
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
        dense_reason = unavailable_reason(self.session.selection, self.pipeline)
        return {
            'yolo': common + detector + self._settings_errors('yolo', settings) + device,
            'geometry': common + grids + phase + self._settings_errors('geometry', settings) + device,
            'all': common + detector + self._settings_errors('all', settings) + device,
            'cells': busy + self.cell_prerequisites(),
            'numeric': busy + self.numeric_prerequisites(),
            'dense': busy + ([dense_reason] if dense_reason else []),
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

    def cell_prerequisites(self):
        errors = []
        if self.session.frame is None:
            errors.append('an image')
        if self.pipeline.cell is None:
            errors.append('a loaded cell model')
        grid = self.session.selection.grid()
        result = self.session.result
        if (grid is None or result is None or not any(candidate is grid for candidate in result.grids)
                or not 0 <= grid.detection_index < len(result.detections)
                or result.detections[grid.detection_index].name != 'grid'):
            errors.append('a selected grid with geometry')
        elif grid.accepted_geometry is None:
            errors.append('accepted grid geometry')
        if grid is not None and result is not None and not self.pipeline.geometry_is_current(result):
            errors.append('current detection and geometry models')
        return errors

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

        self.invalidate_cells()
        if mode in ('geometry', 'all') and previous is not None:
            self.accept_result(RecognitionResult(list(previous.detections), [], previous.detection_timings(),
                                                 previous.detection_provenance, None), geometry_update=True)
        pipeline = self.pipeline
        if mode == 'all':
            model_ids = pipeline.model_ids()
            numeric_id = pipeline.numeric_id
            self.operations.start_worker(
                lambda: pipeline.run_all(image, settings, model_ids, numeric_id),
                lambda outcome: self.publish_complete(outcome, image, model_ids, numeric_id),
                operation='all recognition')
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

        self.operations.start_worker(
            action, lambda result: self.accept_result(result, geometry_update=mode == 'geometry'),
            operation=f'{mode} recognition')

    def run_dense_inspection(self):
        if self.operations.active or self.capture_in_progress():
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
        self.derived_changed()

        def completed(value):
            if value.request is not request or not request.is_current(selection, self.pipeline):
                self.log_event('info', 'dense inspection', 'Obsolete observation or model; completion ignored', self.operations.current_job)
                return
            selection.dense_prediction = value
            self.show_prediction()
            self.derived_changed()
            self.log_event('info', 'dense inspection',
                           f'Diagnostic re-inference: {value.duration_ms:.1f} ms; {value.payload_bytes} host bytes; '
                           f'load ID {request.provenance.model_id}; SHA-256 '
                           f'{request.provenance.checkpoint_sha256 or request.provenance.fingerprint_status}', self.operations.current_job)

        self.operations.start_worker(lambda: predict_dense(pipeline, request), completed, operation='dense inspection')

    def run_cells(self):
        if self.operations.active:
            return
        selection = self.session.selection
        errors = self.cell_prerequisites()
        if errors:
            selection.clear_cells('Cell recognition unavailable: ' + ', '.join(errors))
            self.derived_changed()
            self.warn('Cell recognition', 'Requires: ' + ', '.join(errors))
            return
        image, result, grid = self.session.frame.image, self.session.result, selection.grid()
        pipeline = self.pipeline
        model_id = pipeline.cell_id
        selection.clear_cells('Recognizing cells…')
        revision = selection.cell_revision
        self._cell_job_revision = revision
        self.derived_changed()

        def completed(value):
            if (selection.cell_revision != revision or self.session.frame is None
                    or self.session.frame.image is not image or self.session.result is not result
                    or selection.grid() is not grid or self.pipeline.cell_id != model_id
                    or self.cell_prerequisites()):
                return
            self.publish_cell_result(value)

        self.operations.start_worker(lambda: pipeline.recognize_cells(image, result, grid), completed,
                                     operation='cell recognition')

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
            self.derived_changed()

        self.operations.start_worker(lambda: pipeline.recognize_numeric(image, result, index), completed,
                                     operation='numeric recognition')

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

    def publish_cell_result(self, value: CellRecognition):
        selection = self.session.selection
        selection.cell_result = value
        board = value.board
        valid = int(board.extraction_valid.sum())
        invalid = board.rows * board.columns - valid
        selection.cell_status = (f'Recognized {board.rows} × {board.columns}: {valid} valid, '
                                 f'{invalid} invalid; {value.duration_ms:.1f} ms; '
                                 f'device: {value.execution_device or "unavailable"}')
        self.derived_changed()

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
        cell = outcome.cell
        if cell is not None and (cell.source_image is not image or cell.source_result is not outcome.result
                                 or cell.model_id != model_ids[2]
                                 or not any(grid is cell.grid for grid in outcome.result.grids)):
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
        self.accept_result(outcome.result, selected_grid=cell.grid if cell is not None else None)
        selection = self.session.selection
        selection.numeric_results.update(outcome.numeric_results)
        selection.numeric_status = outcome.numeric_status
        for index, (error, details) in outcome.numeric_errors.items():
            selection.numeric_results[index] = NumericFailure(outcome.result.detections[index], error, details)
            self.log_event('error', 'numeric recognition', f'Detection {index}: {error}\n{details}', self.operations.current_job)
        if outcome.geometry_error:
            self.log_event('error', 'geometry recognition', outcome.geometry_error_details or outcome.geometry_error,
                           self.operations.current_job)
        failures = run_failures(outcome, include_cells=False)
        if cell is not None:
            if selection.grid() is cell.grid:
                self.publish_cell_result(cell)
                if failures:
                    selection.cell_status += ' · Run All: ' + '; '.join(failures)
                    self.status_changed()
            else:
                selection.cell_status = 'Cell recognition failed: selected grid is unavailable.'
                self.log_event('error', 'cell recognition', 'Recognized grid could not be selected', self.operations.current_job)
                self.derived_changed()
            return
        messages = {'no_model': 'Cell recognition skipped: no cell model loaded.',
                    'no_geometry': 'Cell recognition skipped: no accepted grid geometry.',
                    'failed': f'Cell recognition failed: {outcome.error}'}
        selection.cell_status = messages[outcome.cell_status]
        if failures:
            selection.cell_status += ' · Run All: ' + '; '.join(failures)
        self.log_event('error' if outcome.cell_status == 'failed' else 'info', 'cell recognition',
                       outcome.error_details or selection.cell_status, self.operations.current_job)
        self.derived_changed()

    def accept_result(self, result: RecognitionResult, *, geometry_update=False, selected_grid=None):
        self.before_replace()
        selection = self.session.selection
        selection.replace(result, geometry_update=geometry_update, fallback_to_first_grid=True)
        if selected_grid is not None:
            index = next((i for i, grid in enumerate(result.grids) if grid is selected_grid), None)
            identity = selection.snapshot.geometry_id(index) if index is not None else None
            if identity is not None:
                selection.select(identity)
        self.snapshot_changed()
