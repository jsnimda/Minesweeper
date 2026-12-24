from dataclasses import replace
import numpy as np
from itertools import count
from types import SimpleNamespace

import pytest
from PIL import Image

from recognition_lab.diagnostics.performance_report import performance_report
from recognition_lab.recognition.pipeline import CellGridError, Settings
from tests.integration.test_run_all_cells import setup_pipeline, publication_controller
from tests.integration.test_run_all_numeric import configure


@pytest.fixture
def clock(monkeypatch):
    ticks = count(0, 1_000_000)
    monkeypatch.setattr('recognition_lab.recognition.pipeline.perf_counter_ns', lambda: next(ticks))


def test_complete_run_has_operation_scoped_stage_and_numeric_timings(clock):
    pipeline, _ = configure()
    original_cells = pipeline.recognize_cells
    def cells(*args):
        value = original_cells(*args)
        value.board.cell_images = SimpleNamespace(shape=(2, 2, 32, 32, 3))
        return value
    pipeline.recognize_cells = cells
    original = pipeline.recognize_numeric
    def numeric(image, result, index):
        value = original(image, result, index)
        value.duration_ms = .5
        value.crop_image = Image.new('RGB', (4, 2))
        value.inference.input_size = (8, 4)
        value.execution_device = 'cpu'
        return value
    pipeline.recognize_numeric = numeric
    image = np.array(Image.new('RGB', (200, 100)))
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    result, run = outcome.result, outcome.result.run_performance
    assert run.detection.duration_ms == 1 and run.geometry.duration_ms == 1 and run.cell.duration_ms == 3
    assert run.numeric.duration_ms > 0 and run.total_ms >= sum((run.detection.duration_ms, run.geometry.duration_ms, run.numeric.duration_ms, run.cell.duration_ms))
    assert run.numeric_eligible == len(run.numeric_attempts) == 3
    assert [a.detection_index for a in run.numeric_attempts] == [1, 2, 3]
    assert all(a.status == 'completed' and a.duration_ms == 1 and a.inference_ms == .5 for a in run.numeric_attempts)
    assert run.cell_count == 4 and run.cell_valid == 3 and run.model_ids == (1, 2, 3, 4)
    assert run.cell_input_size == (32, 32)
    report = performance_report(result, current_model_ids=(1, 2, 3, 4))
    assert 'Screenshot: 200 × 100 px' in report
    assert 'Attempted: 3' in report and 'Successful: 3' in report and 'Failed: 0' in report
    assert 'Detection index 1 (mine_counter): completed' in report
    assert 'Cell model input: 32 × 32 px per cell' in report
    assert 'Crop: 4 × 2 px' in report and 'Model input: 8 × 4 px' in report and 'Device: cpu' in report
    assert 'Numeric API wall (nested): 0.500 ms' in report
    assert 'Historical operation; current loaded models differ' in performance_report(result, current_model_ids=(1, 2, 3, 9))
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    controller.session.selection.numeric_results.clear()
    assert performance_report(result) == performance_report(outcome.result)
    assert len(result.run_performance.numeric_attempts) == 3


def test_skipped_models_and_zero_numeric_work_are_distinct(clock):
    pipeline, _ = configure(phase=False, cell=False)
    pipeline.numeric = pipeline.numeric_id = None
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    run = outcome.result.run_performance
    assert run.geometry.status == 'skipped (no model)' and run.geometry.duration_ms is None
    assert run.numeric.status == 'skipped (no model)' and run.numeric.duration_ms is None
    assert run.numeric_eligible == 3 and not run.numeric_attempts
    report = performance_report(outcome.result)
    assert 'Numeric recognition status: skipped (no model)' in report
    assert 'Numeric recognition stage (inclusive)' not in report
    assert 'Eligible detections: 3' in report and 'Attempted: 0' in report
    pipeline, _ = configure(phase=False, cell=False, names=())
    run = pipeline.run_all(object(), Settings(), pipeline.model_ids(), 4).result.run_performance
    assert run.numeric.status == 'completed' and run.numeric.duration_ms is not None and not run.numeric_attempts


def test_partial_failures_keep_wall_time_and_report_error(clock):
    pipeline, _ = configure()
    def fail_geometry(*args): raise RuntimeError('geometry problem')
    old = pipeline.recognize_numeric
    def numeric(image, result, index):
        if index == 2: raise ValueError('invalid crop')
        return old(image, result, index)
    pipeline.geometry, pipeline.recognize_numeric = fail_geometry, numeric
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids(), 4)
    run = outcome.result.run_performance
    assert run.geometry.status == 'failed' and run.geometry.duration_ms is not None
    assert run.numeric.status == 'failed' and len(run.numeric_attempts) == 3
    failed = run.numeric_attempts[1]
    assert failed.status == 'failed' and failed.duration_ms == 1 and failed.error == 'ValueError: invalid crop'
    assert run.cell.status == 'skipped (no_geometry)' and run.cell.duration_ms is None
    report = performance_report(outcome.result)
    assert 'Geometry status: failed' in report and 'Successful: 2' in report and 'Failed: 1' in report
    assert 'Failure: ValueError: invalid crop' in report
    image = np.zeros((20, 32, 3), dtype=np.uint8)
    # Verify publication summary with the frame used by the worker.
    outcome = pipeline.run_all(image, Settings(), pipeline.model_ids(), 4)
    controller, _, _ = publication_controller(image, pipeline)
    controller.publish_complete(outcome, image, pipeline.model_ids(), 4)
    assert 'geometry failed' in controller.session.selection.cell_status and '1 numeric recognition failure' in controller.session.selection.cell_status


def test_cell_failure_timing_and_stale_completion(clock):
    pipeline, _, _, _ = setup_pipeline([True])
    def fail(*args): raise CellGridError('cell problem')
    pipeline.recognize_cells = fail
    image = np.zeros((20, 32, 3), dtype=np.uint8); ids = pipeline.model_ids()
    outcome = pipeline.run_all(image, Settings(), ids)
    assert outcome.result.run_performance.cell.status == 'failed'
    assert outcome.result.run_performance.cell.duration_ms == 3
    controller, _, _ = publication_controller(image, pipeline)
    controller.session._frame = replace(controller.session.frame, image=np.zeros((20, 32, 3), dtype=np.uint8))
    controller.publish_complete(outcome, image, ids)
    assert controller.session.selection.snapshot is None
