"""Shared scene policy defaults and invariants for geometry datasets."""
from dataclasses import replace

from synthetic_scenes.sampling.policy import SamplingPolicy


def default_geometry_source_policy():
    """Construct the shared policy with the geometry experiment defaults."""
    policy = SamplingPolicy()
    return replace(
        policy,
        board=replace(
            policy.board,
            cell_size_distribution={
                "uniform": {
                    "weight": 1,
                    "range": (12, 64),
                },
            },
            cell_size_weights_by_longest_dimension=None,
            min_effective_cell_size=None,
        ),
        game_ui=replace(
            policy.game_ui,
            game_zoom_weights={
                1.0: 1,
            },
        ),
        desktop=replace(
            policy.desktop,
            resolution_category_weights={
                "retro": 10,
                "low_res": 25,
                "full_hd": 45,
                "qhd": 20,
                "high_dpi": 0,
                "uhd": 0,
                "ultrawide": 0,
                "portrait": 0,
            },
            display_scale_weights_by_category={
                category: {
                    1.0: 1,
                }
                for category in policy.desktop.resolution_options
            },
        ),
        capture=replace(policy.capture, resize_probability=0.0),
    )


def geometry_source_policy(policy, *, positive):
    """Apply the board-count invariant without changing experimental settings."""
    if not isinstance(policy, SamplingPolicy) or type(positive) is not bool:
        raise ValueError("expected a SamplingPolicy and a boolean polarity")
    if policy.capture.resize_probability != 0.0:
        raise ValueError("geometry generation requires capture resize_probability=0.0")
    return replace(
        policy,
        board=replace(
            policy.board,
            board_count_weights={
                1 if positive else 0: 1,
            },
        ),
    )
