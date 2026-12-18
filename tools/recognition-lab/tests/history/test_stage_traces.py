from types import SimpleNamespace

import pytest

from recognition_lab.execution import Lifecycle
from recognition_lab.history.stage_traces import stage_evidence
from recognition_lab.recognition.trace import ExecutionTrace, TraceSpan


def span(identity, parent, name, status='completed'):
    return TraceSpan(identity, parent, name, 1, 2, 1, 'worker', status)


@pytest.mark.parametrize(('kind', 'name', 'category'), [
    ('yolo', 'Detection API', 'detection'), ('geometry', 'Geometry API', 'geometry'),
    ('cell', 'Cell recognition API', 'cell'), ('numeric', 'Numeric recognition API', 'numeric'),
    ('dense', 'Dense diagnostic re-inference', 'dense_inspection'),
])
@pytest.mark.parametrize('status', ['completed', 'failed'])
def test_independent_stage_mapping(kind, name, category, status):
    root = span(0, None, name, status)
    result = list(stage_evidence(kind, None, ExecutionTrace('id', (root,))))
    assert result == [(name, category, root, Lifecycle(status), None)]
    assert list(stage_evidence(kind, None, None)) == []


def test_explicit_metadata_reconciles_spans_and_missing_evidence():
    root = span(0, None, 'Run All')
    geometry = span(1, 0, 'Geometry stage')
    numeric = span(2, 0, 'Numeric recognition stage')
    good = span(3, 2, 'timer (detection 1)')
    bad = span(4, 2, 'timer (detection 2)', 'failed')
    cell = span(5, 0, 'Cell recognition stage')
    trace = ExecutionTrace('trace', (root, geometry, numeric, good, bad, cell))
    perf = SimpleNamespace(geometry=SimpleNamespace(status='failed'), numeric=SimpleNamespace(status='failed'),
                           cell=SimpleNamespace(status='skipped (no model)'))
    value = SimpleNamespace(result=SimpleNamespace(run_performance=perf))
    records = list(stage_evidence('all', value, trace))
    assert [(r[1], r[3]) for r in records] == [
        ('geometry', Lifecycle.FAILED), ('numeric', Lifecycle.COMPLETED),
        ('numeric', Lifecycle.FAILED), ('cell', Lifecycle.SKIPPED)]
    assert records[0][2] is geometry and records[-1][2] is cell
    without_trace = list(stage_evidence('all', value, None))
    assert [(r[1], r[2], r[3]) for r in without_trace] == [
        ('geometry', None, Lifecycle.FAILED), ('numeric', None, Lifecycle.FAILED), ('cell', None, Lifecycle.SKIPPED)]


def test_numeric_wrapper_with_handled_failure_is_not_completed():
    trace = ExecutionTrace('trace', (span(0, None, 'Run All'), span(1, 0, 'Numeric recognition stage')))
    perf = SimpleNamespace(numeric=SimpleNamespace(status='failed'))
    value = SimpleNamespace(result=SimpleNamespace(run_performance=perf))
    records = list(stage_evidence('all', value, trace))
    assert len(records) == 1 and records[0][3] == Lifecycle.FAILED
