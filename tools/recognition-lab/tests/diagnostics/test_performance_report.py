"""Retained timing accounting; no GUI, checkpoint or device required."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest

from grid_geometry.recognition.adaptive_search import SearchResult, SearchTrial
from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
from grid_geometry.recognition.boundary_search import BoundarySearchObservation, BoundarySearchResult
from recognition_lab.diagnostics.performance_report import grid_workload, performance_report
from recognition_lab.recognition.pipeline import CellGridError, Pipeline, Settings
from recognition_lab.recognition.results import CellRecognition, Crop, GeometryResult, RecognitionResult


def example(index=0):
    prepared = NS(image=NS(size=(40, 40)))
    trial = SearchTrial(0, 1., (0, 0, 40, 40), False, prepared, None, 2., 1.)
    trials = (trial, replace(trial, index=1, scale=.5, inference_ms=3.))
    search = SearchResult((0, 0, 80, 80), trials, 'accepted', 1., selected_trial_index=0)
    observations = tuple(BoundarySearchObservation(prepared, p) for p in (object(), object(), object(), None))
    boundary = BoundarySearchResult(observations, (), (0, 0, 1), 3, 1, 4)
    compact = BoundaryAdaptiveResult('rejected', search, plan=object(), boundary_search=boundary,
                                    final_model_calls=2, reused_predictions=1,
                                    decoding_timings_ms={'lattice': 3., 'signal_alignment': 1., 'global_fft': 1.,
                                                         'global_coherence': .5, 'boundary_consensus': 1.,
                                                         'rectangle_validation': .5})
    return GeometryResult(index, Crop((0, 0, 80, 80), False), compact,
                          {'total grid geometry ms': 30., 'preliminary search ms': 10.,
                           'initial preparation ms': 2., 'final inference and search ms': 12.,
                           'global decoding ms': 5., 'inference interval ms (inclusive)': 10.},
                          {'inference inputs': 4, 'forward passes': 3, 'prediction payload bytes': 19200})


def test_workload_distinguishes_requests_from_actual_inputs():
    work = grid_workload(example())
    assert work.inputs == 4 and work.passes == 3
    assert work.preliminary_inputs == work.final_inputs == 2
    assert work.initial_unique == 2 and work.retry_unique == 2 and work.unpredicted == 1
    assert work.preliminary_reuse == 1 and work.cache_hits == 4
    assert work.retry_prediction_requests == 1
    assert work.dense_equivalent == 4 * 40 * 40 * 9 * 4


def test_report_nested_intervals_and_aggregate_workload():
    grid, other = example(), example(2)
    result = RecognitionResult(grids=[grid, other], timings={'YOLO wall ms': 20., 'YOLO reported inference ms': 10.,
                                                           'geometry wall ms': 65., 'job wall ms': 80.}, job_scope='geometry')
    report = performance_report(result, grid)
    assert 'Scope: Geometry only (detection retained)' in report
    assert 'Job wall (inclusive): 80.000 ms' in report
    assert 'All grid totals (derived sum): 60.000 ms' in report
    assert 'Outside grid intervals (derived remainder): 5.000 ms' in report
    assert 'Actual model inputs: 8' in report and 'Effective inputs / s (derived, predictor interval): 400.00' in report
    assert 'Trial 0 / scale 1: selected' in report and 'Trial 1 / scale 0.5: not selected' in report
    assert 'Other preliminary work (derived remainder): 3.000 ms' in report
    assert 'Other global work (derived remainder): 0.500 ms' in report
    assert 'Outside recognition stages (derived remainder): 1.000 ms' in report
    assert 'Predictor interval (overlaps search stages; not additive): 10.000 ms' in report
    assert 'retry preparation, reuse checks, peak extraction and movement; not separately timed' in report
    assert 'SELECTED GRID 1' in report and 'Grid 3 (rejected)' in report


def test_missing_values_do_not_turn_into_zero_or_negative_remainders():
    grid = example()
    grid.timings['preliminary search ms'] = 1.
    grid.diagnostics.pop('prediction payload bytes')
    other = example(1); other.diagnostics.pop('inference inputs'); other.timings.pop('total grid geometry ms')
    report = performance_report(RecognitionResult(grids=[grid, other]), grid)
    assert 'All grid totals (derived sum): Unavailable' in report
    assert 'Other preliminary work (derived remainder): Unavailable' in report
    assert 'Actual model inputs: Unavailable' in report
    assert 'Compact host output (accounted): Unavailable' in report
    assert 'Dense / compact payload ratio (derived): Unavailable' in report


def test_unresolved_search_has_no_final_stage():
    grid = example()
    compact = grid.compact_result
    grid.compact_result = BoundaryAdaptiveResult('search_unresolved', replace(compact.search, termination='unresolved'))
    grid.diagnostics.update({'inference inputs': 2, 'forward passes': 2})
    report = performance_report(RecognitionResult(grids=[grid]), grid)
    assert 'Initial preparation (not reached or unavailable): Unavailable' in report
    assert 'Global decoding (not reached or unavailable): Unavailable' in report
    assert 'Final model inputs (excludes preliminary reuse): 0' in report
    assert grid_workload(grid).dense_equivalent == 2 * 40 * 40 * 9 * 4


def test_zero_workload_does_not_divide_by_zero():
    grid = GeometryResult(0, Crop((0, 0, 1, 1), False), None,
                          {'inference interval ms (inclusive)': 0.},
                          {'inference inputs': 0, 'forward passes': 0, 'prediction payload bytes': 0})
    report = performance_report(RecognitionResult(grids=[grid]), grid)
    assert 'Mean inputs / pass (derived): Unavailable' in report
    assert 'Effective inputs / s (derived, predictor interval): Unavailable' in report
    assert 'Dense / compact payload ratio (derived): Unavailable' in report


def test_dense_equivalent_unavailable_for_inconsistent_counts():
    grid = example(); grid.diagnostics['inference inputs'] = 5
    assert grid_workload(grid).dense_equivalent is None


def test_cell_and_dense_are_separate_and_cell_seconds_converted():
    grid = example(); result = RecognitionResult(grids=[grid], job_scope='all', job_cell_status='completed')
    board = NS(timing=NS(extraction=.001, input_preparation=.002, forward=.003, decoding=.004, output_materialization=.005))
    cell = CellRecognition(board, object(), result, grid, 1, None, None, 'unavailable', 20.)
    dense = NS(duration_ms=9., payload_bytes=57600)
    report = performance_report(result, grid, cell, dense)
    assert 'Cell outcome at job completion: completed' in report
    assert 'Cell wall (inclusive): 20.000 ms' in report
    assert 'Forward: 3.000 ms' in report and 'Other cell work (derived remainder): 5.000 ms' in report
    assert 'DENSE DIAGNOSTIC RE-INFERENCE (separate)' in report and 'Diagnostic wall: 9.000 ms' in report
    assert 'CURRENT CELL RESULT' not in performance_report(RecognitionResult(), grid, cell)
    assert performance_report(None, grid, cell, dense) == ''


def test_new_geometry_result_carries_only_detection_timings():
    previous = RecognitionResult(timings={'YOLO wall ms': 20., 'YOLO reported inference ms': 10.,
                                          'geometry wall ms': 65., 'job wall ms': 85.}, job_scope='all', job_cell_status='completed')
    result = Pipeline()._geometry_output(previous, Settings(), 'cpu')
    assert result.timings == {'YOLO wall ms': 20., 'YOLO reported inference ms': 10.}
    assert result.job_scope is result.job_cell_status is None
    assert previous.timings['job wall ms'] == 85.


@pytest.mark.parametrize('fail', [False, True])
def test_run_all_retains_job_scope_and_cell_outcome(monkeypatch, fail):
    pipeline = Pipeline(); pipeline.yolo_id, pipeline.phase_id, pipeline.cell_id = 1, 2, 3
    result = RecognitionResult(); pipeline.detect = lambda *args: result
    pipeline.geometry = lambda *args: result
    if fail:
        from recognition_lab.recognition.results import Detection
        result.detections = [Detection('grid', 1., (0, 0, 1, 1))]
        result.grids = [GeometryResult(0, Crop((0, 0, 1, 1), False), NS(accepted=True, candidate_geometry=NS(x_edges=[0,1], y_edges=[0,1])))]
        def fail_cells(*args):
            raise CellGridError('failure')
        pipeline.recognize_cells = fail_cells
    outcome = pipeline.run_all(object(), Settings(), pipeline.model_ids())
    assert result.job_scope == 'all'
    assert result.job_cell_status == outcome.cell_status == ('failed' if fail else 'no_geometry')
    assert result.timings['job wall ms'] >= 0
