"""Statistics preserve selection, attempt, and accepted denominators."""
from copy import deepcopy

import pytest
from synthetic_scenes.attempt_statistics import AttemptCounters

from grid_geometry.dataset.statistics import AcceptedStatistics, attempt_conditionals, configured_distributions
from grid_geometry.dataset.sampling_config import GenerationConfig
from grid_geometry.dataset.source import effective_source_policy


def record(objective, mode, visible_sides):
    return {
        "sample_id": "000000",
        "split": "train",
        "board_id": "board-1",
        "objective": objective,
        "scene_mode": mode,
        "known_pixel_fraction": 0.75,
        "grid_occupancy_fraction": 0.5,
        "grid_coverage_fraction": 0.5,
        "phase_supervision_fraction": 0.5,
        "effective_pitch_x": 20.0,
        "effective_pitch_y": 20.0,
        "final_size": (384, 384),
        "observation_intent": {
            "objective": objective,
            "desired_pitch": 20.0,
            "pitch_band": (16.0, 24.0),
        },
        "preprocessing": {
            "objective": objective,
            "interpolation": "BICUBIC",
            "source_crop": (0.25, 1.25, 384.25, 385.25),
            "actual_scale": (1.0, 1.0),
            "visible_periods": (10.0, 10.0),
            "board_coverage_fraction": 0.5,
            "visible_sides": visible_sides,
            "anchor_side": None,
        },
        "source": {
            "scene_mode": mode,
            "native_size": (500, 500),
            "captured_size": (500, 500),
            "sampling": {
                "games": [{}],
            },
            "capture": {},
            "game": {
                "appearance": {},
            },
            "requested_game": {
                "appearance": {
                    "cell_size": 18,
                },
            },
            "native_board": {
                "rows": 10,
                "columns": 10,
                "resolved_cell_size": 18,
            },
            "native_geometry": {
                "pitch_x": 20.0,
                "pitch_y": 20.0,
            },
        },
    }


def test_accepted_intent_and_realized_boundaries_are_separate():
    sample = record("interior", "grid", {
        "left": True,
        "right": True,
        "top": True,
        "bottom": True,
    })
    stats = AcceptedStatistics()
    stats.add(sample)
    result = stats.result({
        "train": 1,
        "val": 0,
        "test": 0,
    })["overall"]
    assert result["categories"]["objective"] == {
        "interior": 1,
    }
    assert result["categories"]["visible_boundary_count"] == {
        "4": 1,
    }
    joint = result["joint"]["boundary_count_by_objective"][0]
    assert joint["group"] == ["interior", "4"]
    assert joint["conditional_denominator"] == 1
    assert result["numeric"]["sampled_native_cell_size"]["mean"] == 18
    assert result["numeric"]["effective_pitch_x"]["mean"] == 20


def test_conditional_attempt_denominators_count_retries():
    counts = AttemptCounters()
    counts.observe({
        "objective_type": "boundary",
        "objective_source_mode": "boundary|desktop",
    }, [], "rejected", "source_fit")
    counts.observe({
        "objective_type": "boundary",
        "objective_source_mode": "boundary|game",
    }, [], "accepted")
    counts.finish_sample(2, {
        "objective_type": "boundary",
    })
    rows = attempt_conditionals(counts)
    assert len(rows) == 2
    assert all(row["available_mode_denominator"] == 2 for row in rows)
    assert rows[0]["rejection_rate"] == 1
    assert rows[1]["rejection_rate"] == 0
    assert counts.result()["objectives"]["by"]["objective_type"]["boundary"]["selected"] == 1


def test_configured_distributions_use_serialized_effective_policies():
    config = GenerationConfig()
    metadata = {
        "sampling": config.sampling.to_dict(),
        "effective_positive_policy": effective_source_policy(config.sampling, "positive").to_dict(),
        "effective_negative_policy": effective_source_policy(config.sampling, "negative").to_dict(),
    }
    metadata = deepcopy(metadata)
    metadata["sampling"]["observation"]["negative_probability"] = 0.4
    metadata["effective_positive_policy"]["capture"]["upsampling_weights"] = {
        "NEAREST": 1,
    }
    result = configured_distributions(metadata)
    assert result["objective_probabilities"]["negative"] == pytest.approx(0.2)
    assert result["interpolation_weights"]["positive_upsampling"] == {
        "NEAREST": 1,
    }
    assert sum(result["objective_probabilities"].values()) == pytest.approx(1.0)


def test_negative_reference_values_are_not_positive_geometry():
    sample = record("interior", "desktop", {
        "left": False,
        "right": False,
        "top": False,
        "bottom": False,
    })
    sample["board_id"] = None
    sample["objective"] = "hard_negative"
    sample["grid_occupancy_fraction"] = 0.0
    sample["observation_intent"] = {
        "objective": "hard_negative",
        "reference_pitch": 20.0,
        "reference_cell_size": 40,
        "pitch_band": (16.0, 24.0),
    }
    stats = AcceptedStatistics()
    stats.add(sample)
    result = stats.result({
        "train": 1,
    })["overall"]
    assert result["numeric"]["negative_reference_cell_size"]["mean"] == 40
    assert result["numeric"]["negative_reference_pitch"]["mean"] == 20
    assert "native_pitch_x" not in result["numeric"]
    assert "effective_pitch_x" not in result["numeric"]
    assert result["totals"]["negative_images"] == 1


def test_accepted_legibility_statistics():
    stats = AcceptedStatistics()
    sample = record('interior', 'grid', dict.fromkeys(('left', 'right', 'top', 'bottom'), True))
    sample['source']['sampling']['games'][0]['symbol_legibility_enabled'] = True
    sample['source']['native_board']['style_parameters'] = {
        'symbol_legibility': {'font': {'multiplier': 1.5, 'minimum_met': True}}}
    stats.add(sample)
    sample = deepcopy(sample)
    sample['source']['sampling']['games'][0]['symbol_legibility_enabled'] = False
    sample['source']['native_board']['style_parameters'] = {}
    stats.add(sample)
    categories = stats.result({'train': 2})['overall']['categories']
    assert categories['symbol_legibility_enabled'] == {'yes': 1, 'no': 1}
    assert categories['symbol_legibility_enlarged'] == {'yes': 1, 'no': 1}
