"""Observation selection uses stored evidence, including rejected results."""
import numpy as np

from grid_geometry.recognition.boundary_recognition import BoundaryAdaptiveResult
from recognition_lab.inspection.explorer import explorer_items
from recognition_lab.inspection.inspector import inspector_sections
from recognition_lab.inspection.observation_view import canvas_bounds, mask_image
from recognition_lab.recognition.state import RecognitionSelection
from recognition_lab.recognition.results import Detection, GeometryResult
from recognition_lab.viewer.selection import selection_region
from tests.support.observations import example, nodes


def properties(snapshot, identity):
    return {section.title: {p.name: p.value for p in section.properties}
            for section in inspector_sections(snapshot, identity)}


def test_observation_tree_references_original_data_and_selected_fallback():
    result, trials, boundary = example()
    state = RecognitionSelection(); state.replace(result)
    snapshot = state.snapshot
    groups = nodes(snapshot)
    assert list(groups) == ['preliminary', 'plan', 'observations', 'validation']
    assert tuple(snapshot.resolve(n.id) for n in groups['preliminary'].children) == trials
    assert tuple(snapshot.resolve(n.id) for n in groups['observations'].children) == boundary.observations
    assert snapshot.prepared(groups['plan'].id) is None
    tree = explorer_items(snapshot)[0].children[0].children[0].children
    assert tree[0].children[0].summary == 'Scale 0.5 · Selected'
    assert tree[0].children[1].summary == 'Scale 0.5 · Fitted'
    assert [n.summary for n in tree[2].children] == [
        'Initial · Evidence available', 'Retry · Evidence available', 'Retry · No prediction']
    assert state.select(groups['observations'].children[1].id)
    assert state.grid() is result.grids[0]
    assert state.detection_index() == 0
    assert snapshot.prepared(state.selected) is boundary.observations[1].prepared


def test_observation_transforms_masks_and_properties():
    result, trials, boundary = example()
    state = RecognitionSelection(); state.replace(result)
    snapshot = state.snapshot
    groups = nodes(snapshot)
    for node, obs in zip(groups['observations'].children, boundary.observations):
        tile = obs.prepared
        assert selection_region(snapshot, node.id, {}) == canvas_bounds(tile)
        pixels = np.asarray(mask_image(tile))
        assert pixels.shape == (40, 40, 3)
        assert np.array_equal(pixels[:, :, 0] == 255, tile.known_mask)
        assert np.array_equal(pixels[:, :, 0], pixels[:, :, 2])
        info = properties(snapshot, node.id)
        assert info['Observation input']['Known pixels'] == str(tile.known_mask.sum())
        assert info['Boundary-search observation']['Compact evidence available'] == ('Yes' if obs.predicted else 'No')
    assert properties(snapshot, groups['observations'].children[0].id)['Boundary-search observation']['Initially assigned sides'] == 'left, top'
    assert selection_region(snapshot, groups['observations'].children[1].id) == (60., 80., 140., 160.)
    assert properties(snapshot, groups['observations'].children[2].id)['Observation input']['Known bounds (screenshot px)'] == 'Unavailable'
    trial = groups['preliminary'].children[0].id
    assert snapshot.prepared(trial) is trials[0].prepared
    assert properties(snapshot, trial)['Preliminary trial']['Pitch (input px)'] == '16.0, 16.0'
    assert properties(snapshot, trial)['Preliminary trial']['Selected'] == 'Yes'


def test_observation_ids_isolate_grids_and_snapshots():
    result, _, _ = example()
    result.detections.append(Detection('grid', .8, (0, 20, 70, 100)))
    result.grids.append(GeometryResult(1, result.grids[0].crop, result.grids[0].compact_result))
    state = RecognitionSelection(); state.replace(result)
    first = nodes(state.snapshot, 0)['observations'].children[0].id
    second = nodes(state.snapshot, 1)['observations'].children[0].id
    assert first != second
    assert state.select(second) and state.grid() is result.grids[1]
    state.replace(result, geometry_update=True)
    assert state.snapshot.prepared(second) is None
    assert selection_region(state.snapshot, second) is None
    assert state.detection_index() == 1
    assert state.selected.kind == 'detection'
    assert not state.select(second)


def test_preliminary_only_result_remains_inspectable():
    result, _, _ = example()
    old = result.grids[0].compact_result
    result.grids[0].compact_result = BoundaryAdaptiveResult('rejected', old.search)
    state = RecognitionSelection(); state.replace(result)
    groups = nodes(state.snapshot)
    assert list(groups) == ['preliminary', 'validation']
    assert state.snapshot.prepared(groups['preliminary'].children[0].id) is old.search.trials[0].prepared
