"""Per-geometry state, live eligibility and snapshot boundaries."""
from dataclasses import replace

import pytest

from recognition_lab.recognition.state import RecognitionSelection
from tests.support.cells import board, cell_pipeline, grids_result, publish, recognition


def test_equal_geometries_on_one_detection_keep_independent_cells_and_status():
    prediction = board()
    result = grids_result(prediction)
    result.grids.append(replace(result.grids[0]))
    image = object()
    state = RecognitionSelection()
    state.bind_cell_context(lambda: image, cell_pipeline())
    state.replace(result)
    snapshot = state.snapshot
    a, b = snapshot.geometry_id(0), snapshot.geometry_id(1)
    second = publish(state, recognition(image, result, result.grids[1], prediction, duration=42.5))
    first = publish(state, recognition(image, result, result.grids[0], prediction))
    assert state.cell_results() == ((a, first), (b, second))
    assert state.cell_status == 'Cell recognition: 2 recognized grids. No grid selected.'
    revision = state.cell_revision
    state.select(snapshot.detection_id(0))
    assert state.cell_result is first and state.select_cell(1, 2)
    summary = state.cell_status
    assert '2 × 3: 5 valid, 1 invalid' in summary and '25.0 ms' in summary and 'device: cpu' in summary
    state.dense_prediction = object()
    state.select(snapshot.node(a).children[-1].id)
    assert state.selected_cell == (1, 2) and state.dense_prediction is None
    state.select(b)
    assert state.selected_cell is None and state.cell_result is second and '42.5 ms' in state.cell_status
    assert state.select_cell(0, 0)
    state.select(snapshot.detection_id(1))
    assert state.detection().name == 'timer' and state.cell_result is state.selected_cell is None
    assert '2 recognized grids' in state.cell_status
    state.select(None)
    state.select(a)
    assert state.cell_result is first and state.cell_status == summary and state.selected_cell is None
    assert state.cell_revision == revision

    assert state.select_cell(0, 0)
    assert not state.publish_cell_result(b, first)
    assert not state.publish_cell_result(snapshot.detection_id(0), first)
    assert state.publish_cell_result(a, first) and state.selected_cell == (0, 0)
    replacement = publish(state, replace(first, duration_ms=70.))
    assert state.selected_cell is None and state.cell_result is replacement
    assert state.cell_result_for(b) is second
    assert state.select_cell(1, 0)
    state.clear_cell_result(b)
    assert state.selected_cell == (1, 0) and state.cell_results() == ((a, replacement),)
    state.select(b)
    assert 'not been recognized' in state.cell_status
    state.replace(result, fallback_to_first_grid=True)
    assert not state.cell_results() and state.cell_result_for(a) is None
    assert not state.publish_cell_result(a, first)
    publish(state, replacement)
    state.clear_cell_result(a)
    assert state.cell_result is replacement


@pytest.mark.parametrize('change', ['image', 'grid', 'rejected', 'timer', 'orphan', 'detection', 'detection provenance',
                                    'geometry provenance', 'yolo', 'phase', 'cell', 'no cell', 'no id'])
def test_lookup_and_publication_check_live_eligibility(change):
    image, pipeline, prediction = object(), cell_pipeline(), board()
    result = grids_result(prediction)
    state = RecognitionSelection()
    state.bind_cell_context(lambda: image, pipeline)
    state.replace(result, fallback_to_first_grid=True)
    identity = state.geometry_id()
    value = publish(state, recognition(image, result, result.grids[0], prediction))
    assert state.select_cell(0, 1)
    if change == 'image':
        image = object()
    elif change == 'grid':
        result.grids[0] = replace(value.grid)
    elif change == 'rejected':
        value.grid.compact_result.accepted = False
    elif change == 'timer':
        result.detections[0] = replace(result.detections[0], name='timer')
    elif change == 'orphan':
        value.grid.detection_index = -1
    elif change == 'detection':
        result.detections[0] = replace(result.detections[0])
    elif change == 'detection provenance':
        result.detection_provenance = None
    elif change == 'geometry provenance':
        result.geometry_provenance = None
    elif change == 'no cell':
        pipeline.cell = None
    elif change == 'no id':
        pipeline.cell_id = None
    else:
        setattr(pipeline, change + '_id', 99)
    assert state.cell_result is state.selected_cell is None and not state.cell_results()
    assert not state.publish_cell_result(identity, value)
