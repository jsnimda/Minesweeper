"""Focused checks for fractional controlled observations."""
import random

import pytest
from PIL import Image

from grid_geometry.dataset.observation import preprocess_observation, resample_observation
from grid_geometry.sampling import ObservationPolicy


@pytest.mark.parametrize("method", [
    "nearest",
    "bilinear",
    "bicubic",
    "lanczos",
    "mipmap",
])
@pytest.mark.parametrize("crop", [
    (3.25, 4.5, 35.25, 36.5),
    (-5.25, -3.5, 122.75, 124.5),
])
def test_fractional_resampling_known_pixels(method, crop):
    image = Image.new("RGB", (96, 96), (180, 180, 180))
    output, known, scales = resample_observation(image, crop, method, size=(64, 64))
    assert output.size == (64, 64)
    assert scales == (64 / (crop[2] - crop[0]), 64 / (crop[3] - crop[1]))
    left, top, right, bottom = known
    assert 0 <= left < right <= 64
    assert 0 <= top < bottom <= 64
    for y in range(top, bottom):
        for x in range(left, right):
            assert output.getpixel((x, y)) == (180, 180, 180)


def test_ordinary_negative_has_no_geometry_and_known_content():
    image = Image.new("RGB", (500, 400), "white")
    provenance = {
        "observation_downsampling_weights": {"bilinear": 1},
        "capture_parameters": {
            "resampling": "bilinear",
        },
    }
    selection = {
        "objective": "negative",
        "reference_pitch": 20.5,
        "reference_cell_size": 20,
    }
    tile, geometry, metadata = preprocess_observation(
        image,
        {
            "boards": [],
        },
        provenance,
        random.Random(7),
        selection,
        ObservationPolicy(),
    )
    assert tile.size == (384, 384)
    assert geometry is None
    assert metadata["known_pixel_fraction"] > 0
    assert metadata["objective"] == "negative"


@pytest.mark.parametrize("objective", ["interior", "boundary"])
def test_positive_observation_preserves_fractional_geometry(monkeypatch, objective):
    from grid_geometry.dataset import observation
    from grid_geometry.dataset.targets import PhaseGeometry

    geometry = PhaseGeometry(100.25, 100.75, 12.0, 12.0, (100.25, 100.75, 580.25, 580.75))
    monkeypatch.setattr(observation, "captured_geometry", lambda annotations, provenance: geometry)
    image = Image.new("RGB", (700, 700), "white")
    provenance = {
        "observation_downsampling_weights": {"bicubic": 1},
        "capture_parameters": {
            "resampling": "bicubic",
        },
    }
    selection = {
        "objective": objective,
        "desired_pitch": 16.5,
    }
    tile, transformed, metadata = preprocess_observation(
        image, {}, provenance, random.Random(10), selection, ObservationPolicy()
    )
    assert tile.size == (384, 384)
    assert transformed.pitch_x == pytest.approx(16.5)
    assert transformed.origin_x == pytest.approx((geometry.origin_x - metadata["source_crop"][0]) * 1.375)
    assert min(metadata["visible_periods"]) >= 3.0
    if objective == "boundary":
        assert metadata["anchor_side"] in ("left", "right", "top", "bottom")
        assert metadata["anchor_exterior_periods"] >= 0.5


@pytest.mark.parametrize("side", ["left", "right", "top", "bottom"])
def test_each_boundary_anchor_is_feasible(monkeypatch, side):
    from grid_geometry.dataset import observation
    from grid_geometry.dataset.targets import PhaseGeometry

    geometry = PhaseGeometry(200.0, 200.0, 20.0, 20.0, (200.0, 200.0, 600.0, 600.0))
    monkeypatch.setattr(observation, "captured_geometry", lambda annotations, provenance: geometry)

    class ChooseSide(random.Random):
        def choice(self, values):
            assert {candidate[0] for candidate in values} == {"left", "right", "top", "bottom"}
            return next(candidate for candidate in values if candidate[0] == side)

    provenance = {
        "observation_downsampling_weights": {"nearest": 1},
        "capture_parameters": {
            "resampling": "nearest",
        },
    }
    selection = {
        "objective": "boundary",
        "desired_pitch": 20.0,
    }
    _, _, metadata = preprocess_observation(
        Image.new("RGB", (800, 800)), {}, provenance, ChooseSide(4), selection, ObservationPolicy()
    )
    assert metadata["anchor_side"] == side
    assert 0.15 <= metadata["anchor_position"] <= 0.85
    assert metadata["anchor_exterior_periods"] >= 0.5
    assert min(metadata["visible_periods"]) >= 3.0


def test_hard_negative_overlap_is_known():
    image = Image.new("RGB", (500, 400), "white")
    provenance = {
        "observation_downsampling_weights": {"bicubic": 1},
        "capture_parameters": {
            "resampling": "bicubic",
        },
        "designated_application": {
            "captured_visible_bounds": (140, 100, 340, 300),
        },
    }
    selection = {
        "objective": "hard_negative",
        "reference_pitch": 20.0,
        "reference_cell_size": 20,
    }
    _, geometry, metadata = preprocess_observation(
        image, {"boards": []}, provenance, random.Random(6), selection, ObservationPolicy()
    )
    assert geometry is None
    assert min(metadata["visible_application_overlap"]) >= 100


@pytest.mark.parametrize("crop", [
    (1.25, 2.25, 5.25, 6.25),
    (1.25, 2.25, 9.25, 10.25),
])
def test_nearest_samples_mapped_pixel_centers(crop):
    image = Image.new("RGB", (12, 12))
    for y in range(image.height):
        for x in range(image.width):
            image.putpixel((x, y), (x, y, 0))
    output, known, scales = resample_observation(image, crop, "nearest", size=(8, 8))
    assert known == (0, 0, 8, 8)
    for y in range(8):
        for x in range(8):
            source_x = int(crop[0] + (x + 0.5) / scales[0])
            source_y = int(crop[1] + (y + 0.5) / scales[1])
            assert output.getpixel((x, y)) == (source_x, source_y, 0)


@pytest.mark.parametrize("pitch", [10., 20., 30.])
def test_directional_observation_uses_actual_scale(pitch):
    image = Image.new("RGB", (900, 900), "white")
    provenance = {"capture_parameters": {"resampling": "nearest"},
                  "observation_downsampling_weights": {"bicubic": 1}}
    selection = {"objective": "negative", "reference_pitch": pitch, "reference_cell_size": 20}
    _, _, metadata = preprocess_observation(image, {"boards": []}, provenance, random.Random(7), selection, ObservationPolicy())
    expected = "bicubic" if pitch < 20 else "nearest"
    assert metadata["interpolation"] == provenance["observation_interpolation"] == expected
