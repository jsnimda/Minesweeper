"""Policy and geometry-only post-capture preflight coverage."""
import json

import pytest

from synthetic_scenes.provenance import canonical_fingerprint
from synthetic_scenes.sampling.effective_cell_size import meets_minimum_effective_cell_size
from synthetic_scenes.sampling.policies.board import BoardPolicy


def scene(width=101, height=100, cells=(16,)):
    return {'mode': 'desktop', 'screen': {'width': width, 'height': height, 'scale': 1},
            'windows': [{'type': 'minesweeper', 'content': {'appearance': {'cell_size': c, 'zoom': 1}}}
                        for c in cells]}


def plan(*cells):
    return {i: {'cell_size': cell} for i, cell in enumerate(cells)}


def test_threshold_and_capture_rounding():
    request = scene(100, 100)
    assert meets_minimum_effective_cell_size(request, 8, window_plan=plan(16), resize_factor=.5)
    request = scene()
    # 101 * .5 rounds to 50, so the horizontal scale is less than one half.
    assert not meets_minimum_effective_cell_size(request, 8, window_plan=plan(16), resize_factor=.5)
    assert meets_minimum_effective_cell_size(request, 8, window_plan=plan(16), resize_factor=1)


def test_either_axis_and_multi_board():
    assert not meets_minimum_effective_cell_size(scene(100, 101), 8, window_plan=plan(16), resize_factor=.5)
    assert not meets_minimum_effective_cell_size(scene(cells=(20, 16)), 8, window_plan=plan(20, 15), resize_factor=.5)
    assert meets_minimum_effective_cell_size(scene(cells=()), 8, window_plan={}, resize_factor=.1)
    assert meets_minimum_effective_cell_size(scene(), None, window_plan=plan(8), resize_factor=.1)


@pytest.mark.parametrize('value', [0, -1, float('nan'), float('inf'), True, '8'])
def test_invalid_minimum(value):
    with pytest.raises(ValueError):
        BoardPolicy(min_effective_cell_size=value)


def test_explicit_none_minimum_roundtrip_and_fingerprint():
    policy = BoardPolicy(min_effective_cell_size=None)
    snapshot = json.loads(json.dumps(policy.to_dict()))
    assert 'min_effective_cell_size' in snapshot and snapshot['min_effective_cell_size'] is None
    restored = BoardPolicy.from_dict(snapshot)
    assert restored.min_effective_cell_size is None
    assert json.loads(json.dumps(restored.to_dict())) == snapshot
    assert canonical_fingerprint(restored.to_dict()) == canonical_fingerprint(snapshot)


@pytest.mark.parametrize('field', ['min_effective_cell_size', 'use_standard_mine_counts'])
def test_saved_board_requires_current_fields(field):
    snapshot = BoardPolicy().to_dict()
    del snapshot[field]
    before = json.loads(json.dumps(snapshot))
    with pytest.raises(ValueError, match=field):
        BoardPolicy.from_dict(before)
    assert before == json.loads(json.dumps(snapshot))
