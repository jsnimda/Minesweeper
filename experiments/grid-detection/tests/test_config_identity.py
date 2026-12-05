"""Policy configuration snapshots preserve all component settings."""
import json
from synthetic_scenes.sampling_next.policy import SamplingPolicy
from synthetic_scenes.sampling_next.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling_next.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling_next.policies.board import BoardPolicy
from grid_detection.dataset.sampler import resolve_sampling
from grid_detection.dataset.sampling_config import DetectionSamplingConfig


def test_policy_roundtrip_and_detached_snapshot():
    policy = SamplingPolicy(appearance=AppearancePolicy(style=StylePolicy(board_style_weights={'flat': 1})),
                            board=BoardPolicy(board_count_weights={0: 1}))
    config = resolve_sampling(DetectionSamplingConfig(policy=policy))
    snapshot = json.loads(json.dumps(config.to_dict()))
    restored = SamplingPolicy.from_dict(snapshot['policy'])
    assert json.loads(json.dumps(restored.to_dict())) == snapshot['policy']
    policy.board.board_count_weights[0] = 5
    assert config.policy.board.board_count_weights == {0: 1}
    assert snapshot['scene_mode'] == {'desktop': 80, 'game': 20}
