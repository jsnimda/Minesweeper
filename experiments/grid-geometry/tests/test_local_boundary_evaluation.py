from types import SimpleNamespace

import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
import torch
from grid_geometry.evaluation import evaluate as evaluator
from grid_geometry.evaluation.evaluate import summarize_local_boundaries


def local_boundary_record(metadata, fields, hypothesis, monkeypatch):
    height, width = fields.shape[1:]
    x0, y0, x1, y1 = metadata.get("known_box", (0, 0, width, height))
    mask = torch.zeros((height, width), dtype=torch.bool)
    mask[y0:y1, x0:x1] = True
    lattice = None if hypothesis is None else SimpleNamespace(
        origin_x=hypothesis.x.origin, pitch_x=hypothesis.x.pitch,
        origin_y=hypothesis.y.origin, pitch_y=hypothesis.y.pitch,
    )
    monkeypatch.setattr(evaluator, "estimate_local_phase_lattice", lambda _: lattice)
    return evaluator.compact_local_record(
        {"sample_id": "side-test", **metadata}, torch.from_numpy(fields[None]), mask,
    )["local_boundaries"]


def sample():
    # Physical edges are inset from ideal lattice edges by half a gap.
    geometry = PhaseGeometry(20., 30., 20., 20., (21., 31., 99., 89.))
    metadata = {
        "geometry": {
            "origin_x": geometry.origin_x,
            "origin_y": geometry.origin_y,
            "pitch_x": geometry.pitch_x,
            "pitch_y": geometry.pitch_y,
            "visible_box": geometry.visible_box,
        },
        "known_box": (10, 12, 120, 120),
        "board_dimensions": (3, 4),
    }
    known = np.zeros((120, 120), dtype=bool)
    known[12:, 10:] = True
    fields, _, _ = phase_targets((120, 120), geometry, known_mask=known)
    # The predicted lattice can have a different integer index origin.
    hypothesis = SimpleNamespace(
        x=SimpleNamespace(origin=40., pitch=20.),
        y=SimpleNamespace(origin=10., pitch=20.),
    )
    return metadata, fields, hypothesis


def test_exact_physical_sides_and_common_lattice_index(monkeypatch):
    metadata, fields, hypothesis = sample()
    sides = local_boundary_record(metadata, fields, hypothesis, monkeypatch)
    for side, index in (("left", 0), ("right", 4), ("top", 0), ("bottom", 3)):
        result = sides[side]
        assert result["eligible"] and result["central"]
        assert result["expected_index"] == result["predicted_index"] == index
        assert result["integer_error"] == 0
        assert result["exact"] is True
        assert result["error_px"] == pytest.approx(0., abs=.1)


def test_missing_and_wrong_peaks_and_no_lattice_have_distinct_counts(monkeypatch):
    metadata, fields, hypothesis = sample()
    fields[5] = 0.
    fields[6] = np.roll(fields[6], -20, axis=1)
    sides = local_boundary_record(metadata, fields, hypothesis, monkeypatch)
    assert sides["left"]["position"] is None
    assert sides["right"]["integer_error"] == 1
    assert sides["right"]["exact"] is False
    summary = summarize_local_boundaries([{"positive": True, "local_boundaries": sides}])["all"]
    assert summary["eligible"] == 4
    assert summary["recovered"] == summary["snapped"] == 3
    assert summary["missing"] == summary["incorrect"] == 1
    assert summary["exact"] == 2
    assert summary["exact_accuracy"] == .5
    assert summary["total_integer_error"] == 1
    no_lattice = local_boundary_record(metadata, fields, None, monkeypatch)
    summary = summarize_local_boundaries([{"positive": True, "local_boundaries": no_lattice}])["all"]
    assert summary["recovered"] == 3
    assert summary["snapped"] == summary["exact"] == 0
    assert summary["exact_accuracy"] == 0.
    assert summary["total_integer_error"] is None
    assert summary["mean_error_px"] is not None


def test_partial_crop_and_padding_do_not_create_physical_targets(monkeypatch):
    metadata, fields, hypothesis = sample()
    metadata["known_box"] = (30, 12, 120, 120)
    fields[5, :, :30] = 1.
    sides = local_boundary_record(metadata, fields, hypothesis, monkeypatch)
    assert not sides["left"]["eligible"]
    assert sides["left"]["position"] is None
    fields[5, 40:80, 50] = 1.
    sides = local_boundary_record(metadata, fields, hypothesis, monkeypatch)
    assert not sides["left"]["eligible"]
    assert sides["left"]["position"] == 50.5
    summary = summarize_local_boundaries([{"positive": True, "local_boundaries": sides}])["all"]
    assert summary["eligible"] == 3
    assert summary["absent"] == summary["false_detections"] == 1


def test_central_subset_uses_target_not_prediction_and_full_canvas(monkeypatch):
    metadata, fields, hypothesis = sample()
    # Left physical side is now outside the central 70% of the canvas;
    # its predicted peak stays central. Right target is still eligible.
    metadata["geometry"]["visible_box"] = (11., 31., 99., 89.)
    sides = local_boundary_record(metadata, fields, hypothesis, monkeypatch)
    assert sides["left"]["eligible"] and not sides["left"]["central"]
    assert sides["left"]["position"] > .15 * fields.shape[2]
    summary = summarize_local_boundaries([{"positive": True, "local_boundaries": sides}])
    assert summary["all"]["eligible"] == 4
    assert summary["central"]["eligible"] == 3
    assert summary["by_direction"]["left"]["central"]["exact_accuracy"] is None


def test_negatives_measure_false_peaks_even_without_lattice(monkeypatch):
    fields = np.zeros((9, 40, 60), dtype=np.float32)
    fields[7, 12, 15:30] = 1.
    sides = local_boundary_record({"geometry": None}, fields, None, monkeypatch)
    summary = summarize_local_boundaries([{"positive": False, "local_boundaries": sides}])
    assert summary["all"]["eligible"] == 0
    assert summary["all"]["exact_accuracy"] is None
    assert summary["negative"]["absent"] == 4
    assert summary["negative"]["false_detections"] == 1
    assert summary["negative"]["false_detection_rate"] == .25
