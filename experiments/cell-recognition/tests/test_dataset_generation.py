from dataclasses import replace
import json

import pytest

pytest.importorskip("synthetic_scenes", reason="install the development dependencies with uv sync")

from cell_recognition.dataset.sampler import RejectedAttempt, plan_render, sample_request
from cell_recognition.dataset.sampling_config import STATUSES, SamplingConfig


def _fixed_config(*, style="classic", status="new", **overrides):
    settings = {
        "train": 1, "val": 0, "test": 0,
        "board_weights": dict(beginner=1, intermediate=0, expert=0,
                              random_small=0, random_medium=0, random_large=0),
        "appearance": {"board_style_weights": {style: 1}, "colors_enabled": False,
                       "region_background_enabled": False, "region_padding_enabled": False,
                       "microsoft_gap_variation_probability": 0., "rounded_gap_variation_probability": 0.},
        "status_weights": {name: int(name == status) for name in STATUSES},
        "pitch_bins": ((10, 10, 1),),
        "targeted_fraction": 0,
        "question_mark_probability": dict(active=0, lost=0),
        "max_attempts_per_sample": 3,
    }
    return SamplingConfig(**(settings | overrides))


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_sampling_is_seeded_key_order_independent_and_configuration_driven(font_faces):
    config = _fixed_config(style="windows7", status="active", targeted_fraction=1,
                           target_weights=dict(number_5=0, number_6=0, number_7=0, number_8=1),
                           question_mark_probability=dict(active=1, lost=0),
                           question_mark_count_range=(2, 2))
    reordered = SamplingConfig.from_dict(json.loads(json.dumps(config.to_dict(), sort_keys=True)))
    first = sample_request(config, "train", 0, 0, faces=font_faces)
    assert first == sample_request(reordered, "train", 0, 0, faces=font_faces)
    assert (first.rows, first.columns, first.requested_pitch) == (9, 9, 10)
    assert (first.style, first.status, first.target_category, first.requested_question_marks) == (
        "windows7", "active", "number_8", 2,
    )
    retry = sample_request(config, "train", 0, 1, faces=font_faces)
    assert retry.sample_seed == first.sample_seed and retry.game_seed != first.game_seed
    assert sample_request(config, "val", 0, 0, faces=font_faces).sample_seed != first.sample_seed
    assert sample_request(replace(config, seed=43), "train", 0, 0, faces=font_faces) != first


def test_infeasible_target_and_pitch_reject_in_preflight(font_faces):
    config = _fixed_config(style="microsoft", pitch_bins=((7, 7, 1),))
    request = sample_request(config, "train", 0, 0, faces=font_faces)
    # 9 tiles with unit gaps have a width of 80. Their scaled width of 62
    # is inside the area budget but the resulting pitch is below 7 pixels.
    with pytest.raises(RejectedAttempt) as error:
        plan_render(request, config)
    assert error.value.reason == "final_pitch_bin"
    with pytest.raises(RejectedAttempt) as error:
        plan_render(replace(request, status="active", target_category="number_8", mine_count=7), config)
    assert error.value.reason == "target_infeasible"
