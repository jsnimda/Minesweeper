"""Static-policy and scene sampling coverage for the detection migration."""
import json

import pytest

from synthetic_scenes.sampling_next.policy import SamplingPolicy
from synthetic_scenes.sampling_next.policies.board import BoardPolicy
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from grid_detection.dataset.sampler import sample_scene


def test_policy_serialization_and_customization():
    policy = SamplingPolicy(board=BoardPolicy(board_count_weights={0: 1}))
    config = DetectionSamplingConfig(policy=policy, scene_mode={'desktop': 1})
    saved = json.loads(json.dumps(config.to_dict()))
    assert json.loads(json.dumps(SamplingPolicy.from_dict(saved['policy']).to_dict())) == saved['policy']
    assert saved['standalone_image_budget'] == {'max_dimension': 4096, 'max_pixels': 12_000_000}
    with pytest.raises(ValueError):
        DetectionSamplingConfig(scene_mode={'grid': 1})


def test_negative_scene_is_deterministic_and_has_capture():
    config = DetectionSamplingConfig(policy=SamplingPolicy(board=BoardPolicy(board_count_weights={0: 1})),
                                     scene_mode={'desktop': 1})
    first, second = {}, {}
    a = sample_scene(42, config=config, sampling_metadata=first, faces={})
    b = sample_scene(42, config=config, sampling_metadata=second, faces={})
    assert a == b and first == second
    assert not any(window['type'] == 'minesweeper' for window in a['windows'])
    assert first['games'] == [] and 'capture_parameters' in first
