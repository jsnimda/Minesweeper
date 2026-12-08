"""Selection and metadata display for controlled geometry observations."""
from grid_geometry.dataset.visualize import observation_metadata, select_representative_samples
from grid_geometry.evaluation.diagnostics import crop_category


def sample(name, objective, *, anchor=None, sides=(), pitch=20.0, scale=1.0, crop=(0, 0, 384, 384)):
    visible = {
        "left": "left" in sides,
        "right": "right" in sides,
        "top": "top" in sides,
        "bottom": "bottom" in sides,
    }
    return {
        "split": "train",
        "sample_id": name,
        "objective": objective,
        "category": objective,
        "geometry": None if objective in ("negative", "hard_negative") else {
            "pitch_x": pitch,
        },
        "effective_pitch_x": pitch if objective in ("boundary", "interior") else None,
        "effective_pitch_y": pitch if objective in ("boundary", "interior") else None,
        "known_pixel_fraction": 0.8,
        "preprocessing": {
            "anchor_side": anchor,
            "visible_sides": visible,
            "source_crop": crop,
            "actual_scale": (scale, scale),
            "interpolation": "NEAREST",
            "visible_periods": (4.0, 4.0),
        },
        "observation_intent": {
            "desired_pitch": pitch,
            "reference_pitch": 16.0,
            "reference_cell_size": 32,
        },
        "source": {
            "scene_mode": "desktop",
            "captured_size": (384, 384),
            "requested_game": {
                "appearance": {
                    "cell_size": 24,
                },
            },
            "designated_application": {
                "type": "sudoku",
            },
        },
    }


def test_selects_anchors_and_realized_interior_content_deterministically():
    samples = [sample(side, "boundary", anchor=side) for side in ("left", "right", "top", "bottom")]
    samples.extend((
        sample("inside", "interior", pitch=8, scale=0.5),
        sample("complete", "interior", sides=("left", "right", "top", "bottom"), pitch=40, scale=2),
    ))
    first = select_representative_samples(samples, seed=2)
    assert first == select_representative_samples(samples, seed=2)
    assert {item["record"]["preprocessing"]["anchor_side"] for item in first["boundary"]["samples"]} == {
        "left", "right", "top", "bottom",
    }
    reasons = {reason for item in first["interior"]["samples"] for reason in item["reasons"]}
    assert {"no supervised boundary", "all supervised boundaries visible", "upscaling", "downscaling"} <= reasons
    assert "representative" in first["negative"]["unavailable"]


def test_padding_selection_uses_crop_extent_and_negative_metadata():
    no_padding = sample("no-padding", "hard_negative")
    padded = sample("padded", "hard_negative", crop=(-1, 0, 383, 384))
    selected = select_representative_samples([no_padding, padded], seed=3)["hard_negative"]
    padding = [item for item in selected["samples"] if "padding" in item["reasons"]]
    assert len(padding) == 1 and padding[0]["record"]["sample_id"] == "padded"
    text = observation_metadata(padded)
    assert "application=sudoku" in text
    assert "reference pitch=16.0" in text
    assert "actual pitch=" not in text


def test_crop_shape_uses_realized_sides_not_sampling_intent():
    metadata = {
        "category": "interior",
        "preprocessing": {
            "truncated_sides": {
                "left": False,
                "right": False,
                "top": False,
                "bottom": False,
            },
        },
    }
    assert crop_category(metadata) == "complete"
