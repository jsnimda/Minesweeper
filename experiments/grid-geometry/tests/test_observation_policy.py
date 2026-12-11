"""Contract checks for the controlled observation policy."""
from copy import deepcopy
import json
import random

import pytest

from grid_geometry.sampling import ObservationPolicy
from grid_geometry.sampling.planning import anchor_interval, interior_interval, minimize_padding, overlap_interval
from grid_geometry.sampling.selection import select_observation, select_source_mode


def test_policy_json_round_trip_and_defensive_copy():
    modes = {
        "boundary": {
            "desktop": 1,
        },
        "interior": {
            "grid": 1,
        },
        "negative": {
            "desktop": 1,
        },
    }
    pitches = {
        (6.0, 12.0): 1,
    }
    policy = ObservationPolicy(source_mode_weights=modes, pitch_distribution=pitches)
    modes["boundary"]["desktop"] = 9
    pitches[(6.0, 12.0)] = 9
    assert policy.source_mode_weights["boundary"]["desktop"] == 1
    assert policy.pitch_distribution[(6.0, 12.0)] == 1
    serialized = policy.to_dict()
    serialized["source_mode_weights"]["boundary"]["desktop"] = 4
    assert policy.source_mode_weights["boundary"]["desktop"] == 1
    assert ObservationPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy


@pytest.mark.parametrize("kwargs", [
    {
        "negative_probability": -0.1,
    },
    {
        "boundary_probability": float("nan"),
    },
    {
        "boundary_position_range": (0.9, 0.1),
    },
    {
        "min_interior_periods": 0,
    },
    {"pitch_distribution": {
        (6.0, 12.0): 1,
        (11.0, 16.0): 1,
    }},
    {"negative_objective_weights": {
        "ordinary": 0,
        "hard": 0,
    }},
    {
        "hard_negative_applications": ("unknown",),
    },
    {"source_mode_weights": {
        "boundary": {
            "desktop": 1,
        },
        "interior": {
            "grid": 1,
        },
        "negative": {
            "game": 1,
        },
    }},
])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        ObservationPolicy(**kwargs)


def test_seeded_intent_and_source_mode():
    policy = ObservationPolicy()
    first = random.Random(42)
    second = random.Random(42)
    for _ in range(100):
        selection = select_observation(first, policy)
        assert selection == select_observation(second, policy)
        assert select_source_mode(first, policy, selection["objective"]) == select_source_mode(
            second, policy, selection["objective"]
        )
        pitch = selection.get("desired_pitch", selection.get("reference_pitch"))
        assert selection["pitch_band"][0] <= pitch <= selection["pitch_band"][1]


def test_crop_intervals_and_minimum_padding():
    assert interior_interval(10, 110, 30) == (10, 80)
    assert interior_interval(10, 30, 100) == (-70, 10)
    assert overlap_interval(10, 110, 30, 20) == (0, 90)
    assert overlap_interval(10, 20, 30, 20) is None
    assert minimize_padding((-10, 40), 100, 30) == (0, 40)
    assert minimize_padding((-30, -10), 100, 30) == (-10, -10)
    assert minimize_padding((-100, 100), 30, 100) == (-70, 0)


@pytest.mark.parametrize("leading", [True, False])
def test_anchor_interval_requires_interior_and_exterior(leading):
    interval = anchor_interval(20, 120, 80, 0, 140, 10, (0.15, 0.85), 3, 0.5, leading=leading)
    assert interval is not None
    assert anchor_interval(20, 120, 80, 20, 120, 10, (0.15, 0.85), 3, 0.5, leading=leading) is None


def test_shared_policy_defaults_and_board_count_invariant():
    from synthetic_scenes.sampling.policy import SamplingPolicy
    from grid_geometry.dataset.sampling_config import GeometrySamplingConfig
    from grid_geometry.sampling.source_policy import geometry_source_policy

    shared = SamplingPolicy()
    shared_before = shared.to_dict()
    policy = GeometrySamplingConfig().policy
    before = policy.to_dict()
    positive = geometry_source_policy(policy, positive=True)
    negative = geometry_source_policy(policy, positive=False)
    assert shared.to_dict() == shared_before
    assert policy.to_dict() == before
    assert positive.board.board_count_weights == dict([(1, 1)])
    assert negative.board.board_count_weights == dict([(0, 1)])
    assert positive.board.cell_size_distribution["uniform"]["range"] == (12, 64)
    assert positive.board.cell_size_weights_by_longest_dimension is None
    assert positive.game_ui.game_zoom_weights == dict([(1.0, 1)])
    assert positive.capture.resize_probability == 0.0
    assert positive.capture.upsampling_weights == shared.capture.upsampling_weights
    assert positive.desktop.resolution_category_weights == {
        "retro": 10,
        "low_res": 25,
        "full_hd": 45,
        "qhd": 20,
        "high_dpi": 0,
        "uhd": 0,
        "ultrawide": 0,
        "portrait": 0,
    }
    assert all(weights == dict([(1.0, 1)]) for weights in positive.desktop.display_scale_weights_by_category.values())


def test_incompatible_capture_settings_are_rejected():
    from dataclasses import replace
    from grid_geometry.dataset.sampling_config import GeometrySamplingConfig

    policy = GeometrySamplingConfig().policy
    resized = replace(policy, capture=replace(policy.capture, resize_probability=0.1))
    with pytest.raises(ValueError, match="resize_probability"):
        GeometrySamplingConfig(policy=resized)
    unsupported = replace(policy, capture=replace(policy.capture, upsampling_weights={
        "BOX": 1,
    }))
    with pytest.raises(ValueError, match="resampling"):
        GeometrySamplingConfig(policy=unsupported)


def test_custom_shared_distributions_round_trip_and_affect_fingerprint():
    from dataclasses import replace
    from synthetic_scenes.sampling.policy import SamplingPolicy
    from grid_geometry.dataset.config_identity import config_fingerprint
    from grid_geometry.dataset.sampling_config import GeometrySamplingConfig
    from grid_geometry.dataset.source import effective_source_policy

    shared = SamplingPolicy()
    custom = replace(
        shared,
        game_ui=replace(shared.game_ui, game_zoom_weights={
            1.25: 1,
        }),
        desktop=replace(
            shared.desktop,
            resolution_category_weights={
                "full_hd": 1,
            },
            display_scale_weights_by_category={
                category: {
                    1.25: 1,
                }
                for category in shared.desktop.resolution_options
            },
        ),
        capture=replace(shared.capture, resize_probability=0.0),
    )
    sampling = GeometrySamplingConfig(policy=custom)
    restored = GeometrySamplingConfig.from_dict(json.loads(json.dumps(sampling.to_dict())))
    assert json.loads(json.dumps(restored.policy.to_dict())) == json.loads(json.dumps(sampling.policy.to_dict()))
    assert restored.policy.board.cell_size_weights_by_longest_dimension is not None
    for objective in ("positive", "negative"):
        effective = effective_source_policy(restored, objective)
        expected = deepcopy(restored.policy.to_dict())
        expected["board"]["board_count_weights"] = [[1 if objective == "positive" else 0, 1]]
        assert effective.to_dict() == expected
    default_identity = {
        "sampling": GeometrySamplingConfig().to_dict(),
    }
    custom_identity = {
        "sampling": sampling.to_dict(),
    }
    assert config_fingerprint(default_identity) != config_fingerprint(custom_identity)


def test_shared_legibility_snapshot_round_trip():
    from dataclasses import replace
    from grid_geometry.dataset.sampling_config import GeometrySamplingConfig
    from grid_geometry.dataset.config_identity import config_fingerprint
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy
    config = GeometrySamplingConfig()
    assert config.policy.legibility.probability == .5
    off = replace(config, policy=replace(config.policy, legibility=LegibilityPolicy(0.)))
    data = off.to_dict()
    assert data['policy']['legibility'] == {'probability': 0.}
    assert GeometrySamplingConfig.from_dict(data).to_dict() == data
    assert config_fingerprint({'sampling': config.to_dict()}) != config_fingerprint({'sampling': data})
