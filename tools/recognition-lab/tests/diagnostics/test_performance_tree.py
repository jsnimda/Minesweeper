"""Profiler accounting without Qt or device operations."""
from dataclasses import replace
from types import SimpleNamespace as NS

import pytest
from PIL import Image

from recognition_lab.diagnostics.performance_tree import execution_measurements
from recognition_lab.recognition.results import (CompleteRecognition, NumericAttemptPerformance, NumericRecognition,
                                                RecognitionResult, RunPerformance, StagePerformance, Crop)
from tests.diagnostics.test_performance_report import example
from tests.support.cells import board, grids_result, recognition


def child(node, key):
    return next(n for n in node.children if n.key == key)


def run_record():
    return RunPerformance(100., StagePerformance('completed', 20.), StagePerformance('completed', 60.),
                          StagePerformance('failed', 5.), StagePerformance('completed', 14.), 2,
                          (NumericAttemptPerformance(1, 'timer', 'completed', 2., 1., (8, 4), (16, 8), 'cpu'),
                           NumericAttemptPerformance(2, 'mine_counter', 'failed', 2., error='bad crop')),
                          (300, 200), (1, 2, 3, 4), ('a', 'b', 'c', 'd'), ('x', 'y', 'z', 'w'),
                          6, 5, 'cpu', (32, 32))


def measurements(kind, value):
    return [node for _, node in execution_measurements(kind, value)]


def test_run_all_measurement_boundaries_remain_distinct():
    b = board()
    result = grids_result(b)
    result.run_performance = run_record()
    result.job_scope = 'all'
    result.timings = {'job wall ms': 101., 'YOLO wall ms': 18., 'YOLO reported inference ms': 6.}
    value = recognition(object(), result, result.grids[0], b, duration=42.)
    job, run, detection, geometry, cells = measurements('all', CompleteRecognition(result, 'completed', cell_results={0: value}))
    assert run.duration_ms == 100. and job.duration_ms == 101.
    assert child(run, 'cells').duration_ms == 14.
    assert child(run, 'cells').inputs == 6
    assert child(run, 'other').duration_ms == 1.
    assert cells.duration_ms == 42. and detection.duration_ms == 18.
    assert dict(run.details)['Model load IDs'] == '(1, 2, 3, 4)'
    numeric = child(run, 'numeric')
    assert numeric.status == 'failed' and numeric.children[1].status == 'failed'
    assert dict(numeric.children[1].details)['Failure'] == 'bad crop'
    assert numeric.children[0].children[0].duration_ms == 1.


def test_geometry_workload_and_nested_timing_are_not_double_counted():
    a, b = example(), example(0)
    result = RecognitionResult(grids=[a, b], timings={'geometry wall ms': 65.})
    geometry, = measurements('geometry', result)
    assert (geometry.inputs, geometry.passes) == (8, 6)
    assert child(geometry, 'other').duration_ms == 5.
    grid = child(geometry, '0')
    assert child(geometry, '1').key != grid.key
    assert (grid.inputs, grid.passes) == (4, 3)
    assert child(grid, 'final').inputs == 2
    assert child(grid, 'preliminary').inputs == 2
    assert child(grid, 'predictor').measurement == 'Overlapping aggregate'
    assert child(grid, 'other').duration_ms == 1.
    assert child(grid, 'preliminary').children[-1].duration_ms == 3.
    assert child(child(grid, 'decoding'), 'other').duration_ms == .5
    assert child(grid, 'preliminary').share(grid) == pytest.approx(100 / 3)
    assert dict(grid.details)['Exact preliminary prediction reuses'] == '1'


def test_missing_and_skipped_measurements_are_not_zero():
    g = example(); g.diagnostics.pop('inference inputs')
    g.timings['preliminary search ms'] = 1.
    result = RecognitionResult(grids=[g], timings={'geometry wall ms': 20.})
    result.run_performance = replace(run_record(), geometry=StagePerformance('failed', None),
                                     cell=StagePerformance('skipped (no geometry)', None))
    run = measurements('all', CompleteRecognition(result, 'no_geometry'))[0]
    assert child(run, 'other').duration_ms is None
    assert child(run, 'cells').duration_ms is None and child(run, 'cells').status.startswith('skipped')
    geometry, = measurements('geometry', result)
    assert geometry.inputs is None and child(geometry, 'other').duration_ms is None
    grid = child(geometry, '0')
    assert child(grid, 'preliminary').children[-1].duration_ms is None
    assert dict(grid.details)['Effective inputs per second'] == 'Unavailable'


def test_retained_cells_and_numeric_are_independent_and_units_are_correct():
    a, b = board(), board(offset=12)
    a.timing = NS(extraction=.001, input_preparation=.002, forward=.003, decoding=.004, output_materialization=.005)
    result = grids_result(a, b)
    image = object()
    first, second = (recognition(image, result, g, board, duration=20.) for g, board in zip(result.grids, (a,b)))
    crop = Image.new('RGB', (4, 2))
    numeric = NumericRecognition(NS(original_size=crop.size, input_size=(8, 4)), image, result, 2,
                                 result.detections[2], Crop((0, 0, 4, 2), False), crop, 4, 'p', 'h', 'available', 'cpu', 2.)
    one, = measurements('cell', first)
    two, = measurements('cell', second)
    assert one.key != two.key and one.label.startswith('Grid 1') and two.label.startswith('Grid 2')
    assert one.inputs == 6 and dict(one.details)['Extraction valid'] == '5'
    assert child(one, 'forward').duration_ms == 3. and child(one, 'other').duration_ms == 5.
    assert child(one, 'forward').passes is None
    assert dict(child(one, 'forward').details)['Outputs'] == 'Visible logits or surface/content logits'
    assert two.children == ()
    assert measurements('numeric', numeric)[0].duration_ms == 2.


def test_run_all_cell_measurements_use_each_grids_forward_spans():
    from recognition_lab.recognition.trace import TraceRecorder

    first, second = board(), board(offset=12)
    first.timing = second.timing = NS(extraction=.001, forward=.003)
    result = grids_result(first, second)
    image = object()
    recorder = TraceRecorder()
    roots = {}
    with recorder.span('Run All'):
        for index, calls in enumerate((((2, 1), (4, 1)), ((None, None),))):
            with recorder.span('Grid') as root:
                roots['cell', index] = root
                with recorder.span('Extraction', inputs=6, device='cpu'):
                    pass
                with recorder.span('Forward (synchronized)', device='cpu'):
                    for inputs, passes in calls:
                        with recorder.span('Cell model forward (host call)', inputs=inputs, passes=passes, device='cpu'):
                            pass
    result.execution_trace = recorder.snapshot()
    completed = CompleteRecognition(result, 'completed',
                                    cell_results={i: recognition(image, result, grid, prediction)
                                                  for i, (grid, prediction) in enumerate(zip(result.grids, (first, second)))},
                                    operation_spans=roots)
    nodes = dict(execution_measurements('all', completed))
    measured, unavailable = (nodes['cell', i] for i in range(2))
    assert (measured.inputs, measured.passes) == (6, 2)
    assert (child(measured, 'forward').inputs, child(measured, 'forward').passes) == (6, 2)
    assert child(measured, 'extraction').inputs == 6
    assert dict(measured.details)['Extraction valid'] == '5'
    assert unavailable.inputs is None and unavailable.passes is None
