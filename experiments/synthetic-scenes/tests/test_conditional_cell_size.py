"""Conditional and independent logical cell-size policy."""
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from random import Random

import pytest

from synthetic_scenes.sampling.board import sample_cell_size
from synthetic_scenes.sampling.constants.board import CELL_SIZE_DISTRIBUTION
from synthetic_scenes.sampling.policies.board import BoardPolicy
from synthetic_scenes.sampling.policy import SamplingPolicy


class RecordingRandom(Random):
    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        self.seen = dict(zip(population, weights))
        return [population[0]]


@pytest.mark.parametrize('longest,expected', [
    (5, (20, 65, 13, 2)), (19, (20, 65, 13, 2)),
    (20, (30, 60, 9, 1)), (39, (30, 60, 9, 1)),
    (40, (50, 45, 4, 1)), (69, (50, 45, 4, 1)),
    (70, (70, 27, 2, 1)), (100, (70, 27, 2, 1)),
    (9, (20, 65, 13, 2)), (16, (20, 65, 13, 2)),
    (30, (30, 60, 9, 1)),
])
def test_conditional_weights_and_orientation(longest, expected):
    policy = BoardPolicy()
    names = ('small', 'normal', 'large', 'extra_large')
    for rows, columns in ((5, longest), (longest, 5)):
        rng = RecordingRandom(12)
        sample_cell_size(rng, policy=policy, rows=rows, columns=columns)
        assert rng.seen == dict(zip(names, expected))


def test_ranges_and_seeded_sampling():
    policy = BoardPolicy()
    assert {k: v['range'] for k, v in policy.cell_size_distribution.items()} == {
        'small': (12, 19), 'normal': (20, 32), 'large': (33, 48), 'extra_large': (49, 64)}
    a, b = Random(51), Random(51)
    assert [sample_cell_size(a, policy=policy, rows=16, columns=30) for _ in range(20)] == [
        sample_cell_size(b, policy=policy, rows=16, columns=30) for _ in range(20)]


def test_custom_and_independent_policies():
    custom = {'only': {'weight': 1, 'range': (8, 10)}}
    for policy in (BoardPolicy(cell_size_distribution=custom), replace(BoardPolicy(), cell_size_distribution=custom)):
        assert policy.cell_size_weights_by_longest_dimension is None
        assert sample_cell_size(Random(1), policy=policy)['cell_size_category'] == 'only'
    independent = SamplingPolicy(board=BoardPolicy(cell_size_weights_by_longest_dimension=None))
    snapshot = json.loads(json.dumps(independent.to_dict()))
    assert "cell_size_weights_by_longest_dimension" not in snapshot["board"]
    digest = lambda value: hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    restored = SamplingPolicy.from_dict(snapshot)
    assert json.loads(json.dumps(restored.to_dict())) == snapshot
    assert digest(restored.to_dict()) == digest(snapshot)
    assert restored.board.cell_size_distribution == CELL_SIZE_DISTRIBUTION
    assert restored.board.cell_size_weights_by_longest_dimension is None


def test_serialization_and_invalid_conditional_policy():
    policy = BoardPolicy()
    assert BoardPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    bad = deepcopy(policy.to_dict())
    bad['cell_size_weights_by_longest_dimension'][1]['range'] = (21, 39)
    with pytest.raises(ValueError):
        BoardPolicy.from_dict(bad)
    assert SamplingPolicy().to_dict()['board']['cell_size_weights_by_longest_dimension']


@pytest.mark.parametrize('module,config,accessor', [
    ('grid_detection.dataset.sampling_config', 'DetectionSamplingConfig', 'policy'),
    ('grid_geometry.dataset.sampling_config', 'GeometrySamplingConfig', 'policy'),
    ('cell_recognition.dataset.generation_config', 'GenerationConfig', 'sampling'),
])
def test_experiment_defaults_use_shared_conditional_policy(module, config, accessor):
    imported = pytest.importorskip(module)
    sampling = getattr(getattr(imported, config)(), accessor)
    assert sampling.board.cell_size_weights_by_longest_dimension == BoardPolicy().cell_size_weights_by_longest_dimension
