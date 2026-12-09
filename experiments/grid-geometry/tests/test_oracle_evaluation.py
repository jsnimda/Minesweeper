"""Exercise recognition against exact, masked phase targets."""
import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, known_mask_from_metadata, phase_targets
from grid_geometry.evaluation import evaluate


def oracle_fields(metadata, size=(384, 384)):
    """Create ideal prediction fields without exposing target masks to recognition."""
    data = metadata.get("geometry")
    geometry = PhaseGeometry(**data) if data is not None else None
    targets, phase_mask, occupancy_mask = phase_targets(
        size,
        geometry,
        known_mask=known_mask_from_metadata(size, metadata),
        observed_box=metadata["known_box"],
    )
    fields = targets.copy()
    fields[:4, ~phase_mask] = 0.0
    fields[:, ~occupancy_mask] = 0.0
    return fields, targets, phase_mask, occupancy_mask


def observation(category):
    boxes = {
        "complete": [0, 0, 384, 384],
        "partial": [100, 100, 260, 260],
        "negative": [20, 30, 350, 340],
    }
    box = boxes[category]
    negative = category == "negative"
    return {
        "sample_id": category,
        "category": "interior" if category == "partial" else category,
        "complete": category == "complete",
        "board_id": None if negative else "board",
        "board_dimensions": None if negative else [10, 10],
        "known_box": box,
        "known_pixel_fraction": (box[2] - box[0]) * (box[3] - box[1]) / (384 * 384),
        "geometry": None if negative else {
            "origin_x": 80.25,
            "origin_y": 80.25,
            "pitch_x": 20.0,
            "pitch_y": 20.0,
            "visible_box": [80.25, 80.25, 280.25, 280.25],
        },
    }


def test_oracle_masks_phase_and_unknown_pixels_without_mutating_targets():
    metadata = observation("complete")
    metadata["known_box"] = [20, 30, 350, 340]
    metadata["known_pixel_fraction"] = (330 * 310) / (384 * 384)
    fields, targets, phase, known = oracle_fields(metadata)
    original = targets.copy()
    np.testing.assert_array_equal(fields[:4, phase], targets[:4, phase])
    assert not fields[:4, ~phase].any()
    assert not fields[:, ~known].any()
    np.testing.assert_array_equal(fields[4:, known], targets[4:, known])
    assert np.any((fields[4] > 0) & (fields[4] < 1))
    assert all(fields[channel].any() for channel in range(5, 9))
    fields[:] = 0
    np.testing.assert_array_equal(targets, original)


def test_negative_oracle_is_zero():
    fields, targets, phase, known = oracle_fields(observation("negative"))
    assert not targets.any()
    assert not fields.any()
    assert not phase.any()
    assert known.any() and not known.all()


@pytest.mark.parametrize("category", ["complete", "partial", "negative"])
def test_oracle_recognition_uses_fields_and_known_crop_only(category, monkeypatch):
    metadata = observation(category)
    fields, _, _, _ = oracle_fields(metadata)
    original_decode = evaluate.decode_phase
    seen = []

    def decode(values):
        # The decoder receives only the nine fields cropped to the known region.
        x0, y0, x1, y1 = metadata["known_box"]
        np.testing.assert_array_equal(values, fields[:, y0:y1, x0:x1])
        seen.append(values.shape)
        return original_decode(values)

    monkeypatch.setattr(evaluate, "decode_phase", decode)
    decoded, validation = evaluate.local_recognition(metadata, fields)
    local = evaluate.geometry_record(metadata, decoded, validation)
    global_result = evaluate.global_record(metadata, fields, "boundary_aware")
    assert len(seen) == 2
    assert local["sample_id"] == category
    if category == "negative":
        assert not local["local_accepted"]
        assert not global_result["accepted"]
        assert local["local_correct"] is None
        assert global_result["correct"] is None
    else:
        assert local["local_correct"] is True
        if category == "complete":
            assert global_result["correct"] is True
        else:
            assert global_result["correct"] is None
            assert not global_result["accepted"]
