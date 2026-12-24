import numpy as np
"""Deliver cell completions explicitly to exercise identity changes during a job."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from recognition_lab.app.operations import Operation
from recognition_lab.capture.frame import Frame
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition
from tests.support.recognition import recognition_controller, recognition_session


@pytest.fixture
def job():
    image, pipeline = np.zeros((20, 32, 3), dtype=np.uint8), cell_pipeline()
    predictions = board(), board(offset=10)
    result = grids_result(*predictions)
    session = recognition_session(image, result)
    state = session.selection
    pending, logs, warnings = [], [], []
    operations = SimpleNamespace(active=False, current_job=1,
                                 start_worker=lambda fn, done, **kw: pending.append((fn, done)))
    controller = recognition_controller(session, pipeline, operations,
                                        log_event=lambda *args: logs.append(args),
                                        warn=lambda *args: warnings.append(args))
    state.select(state.snapshot.geometry_id(0))
    first, second = [publish(state, recognition(image, result, grid, prediction))
                     for grid, prediction in zip(result.grids, predictions)]
    pipeline.recognize_cells = lambda image, result, grid: recognition(image, result, grid, predictions[0], duration=77.)
    return SimpleNamespace(controller=controller, state=state, first=first, second=second, pending=pending,
                           logs=logs, warnings=warnings, pipeline=pipeline)


@pytest.mark.parametrize('target', ['timer', 'grid', 'none'])
def test_retry_only_replaces_target_and_preserves_user_selection(job, target):
    state = job.state
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    assert state.select_cell(1, 1)
    job.controller.run_cells()
    assert state.selected_cell is state.cell_result is None and state.cell_results() == ((b, job.second),)
    assert state.cell_status == 'Recognizing cells…'
    selection = {'timer': state.snapshot.detection_id(2), 'grid': b, 'none': None}[target]
    state.select(selection)
    if target == 'grid':
        assert state.select_cell(0, 1)
    assert 'Recognizing' not in state.cell_status
    job.pipeline.numeric_id = 9
    job.controller.invalidate_model_results('numeric')
    worker, done = job.pending.pop()
    value = worker()
    assert value.grid is job.first.grid
    done(value)
    assert state.selected == selection and state.cell_results() == ((a, value), (b, job.second))
    if target == 'grid':
        assert state.selected_cell == (0, 1) and '25.0 ms' in state.cell_status
    else:
        assert '2 recognized grids' in state.cell_status
    state.select(a)
    assert state.cell_result is value and '77.0 ms' in state.cell_status


@pytest.mark.parametrize('change', ['image', 'frame', 'snapshot', 'grid', 'rejected', 'yolo', 'phase', 'cell',
                                    'clear', 'clear target', 'revision', 'superseded'])
def test_obsolete_completion_cannot_publish(job, change):
    state = job.state
    controller = job.controller
    controller.run_cells()
    worker, done = job.pending.pop()
    value = worker()
    if change == 'image':
        controller.session._frame = replace(controller.session.frame, image=controller.session.frame.image.copy())
    elif change == 'frame':
        controller.session.replace_frame(Frame(value.source_image, None, 'replaced'))
    elif change == 'snapshot':
        state.replace(value.source_result, fallback_to_first_grid=True)
    elif change == 'grid':
        state.replace(replace(value.source_result, grids=[replace(value.grid), job.second.grid]))
    elif change == 'rejected':
        value.grid.compact_result.accepted = False
    elif change == 'clear':
        state.clear_cells()
    elif change == 'clear target':
        state.clear_cell_result(state.geometry_id())
    elif change == 'revision':
        state.cell_revision += 1
    elif change == 'superseded':
        publish(state, job.first)
    else:
        setattr(job.pipeline, change + '_id', 99)
    done(value)
    assert state.cell_result is (job.first if change == 'superseded' else None)
    assert 'Recognizing' not in state.cell_status
    assert 'Obsolete' in job.logs[-1][2]


@pytest.mark.parametrize('field', ['source_image', 'source_result', 'grid', 'model_id'])
def test_mismatched_return_rejected_even_if_request_is_current(job, field):
    job.controller.run_cells()
    worker, done = job.pending.pop()
    value = worker()
    wrong = dict(source_image=object(), source_result=replace(value.source_result),
                 grid=job.second.grid, model_id=99)
    done(replace(value, **{field: wrong[field]}))
    assert job.state.cell_result is None and 'failed' in job.state.cell_status
    assert job.state.cell_result_for(job.state.snapshot.geometry_id(1)) is job.second
    assert 'identity mismatch' in job.logs[-1][2]


@pytest.mark.parametrize('obsolete', [False, True])
def test_failure_belongs_to_original_grid_and_obsolete_failure_is_suppressed(job, obsolete):
    state = job.state
    a, b = state.snapshot.geometry_id(0), state.snapshot.geometry_id(1)
    job.controller.run_cells()
    operation = Operation(1, 'cell recognition', True, job.pending.pop()[1])
    state.select(b)
    assert state.select_cell(1, 1)
    summary = state.cell_status
    if obsolete:
        publish(state, job.first)
    assert job.controller.handle_failure(operation, 'problem', 'details')
    assert state.selected == b and state.selected_cell == (1, 1) and state.cell_status == summary
    state.select(a)
    if obsolete:
        assert state.cell_result is job.first and not job.warnings and 'Obsolete' in job.logs[-1][2]
    else:
        assert state.cell_result is None and 'failed: problem' in state.cell_status
        assert job.warnings == [('cell recognition failed', 'problem')] and job.logs[-1][0] == 'error'


def test_invalid_requests_leave_all_cells_intact(job):
    before = job.state.cell_results()
    for identity in (None, job.state.snapshot.detection_id(2)):
        job.state.select(identity)
        job.controller.run_cells()
        assert job.state.cell_results() == before and '2 recognized grids' in job.state.cell_status
    assert not job.pending and len(job.warnings) == 2


@pytest.mark.parametrize('mode', ['yolo', 'geometry', 'all'])
def test_upstream_rerun_invalidates_every_grid_at_dispatch(job, mode):
    job.controller.run(mode)
    assert len(job.pending) == 1 and not job.state.cell_results()
