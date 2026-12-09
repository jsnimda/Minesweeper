"""Focused learned-evaluation strategy and physical-side reporting checks."""
from types import SimpleNamespace

import numpy as np
import pytest

from grid_geometry.evaluation import evaluate as evaluator
from grid_geometry.evaluation.reporting import physical_boundary_summary
from grid_geometry.evaluation.runs import recognition_fingerprint


def test_physical_targets_respect_crop_and_fractional_coordinates():
    metadata = {
        "known_box": [10, 10, 40, 40],
        "geometry": {
            "visible_box": [12.25, 4.5, 45.75, 30.5],
            "pitch_x": 8.,
            "pitch_y": 10.,
        },
    }
    sides = {
        "left": {"physical_position": 13.25, "confirmed": False},
        "top": {"physical_position": 11., "confirmed": True},
        "bottom": {"physical_position": 31., "confirmed": True},
    }
    record = evaluator.physical_boundary_record(metadata, sides)
    assert record["left"]["eligible"] and record["left"]["error_px"] == 1
    assert record["left"]["error_cells"] == pytest.approx(.125)
    assert not record["top"]["eligible"] and record["top"]["error_px"] is None
    assert not record["right"]["eligible"] and record["right"]["position"] is None
    assert record["bottom"]["error_cells"] == pytest.approx(.05)
    assert not record["left"]["confirmed"]


def test_physical_summary_denominators_and_legacy_unavailable():
    assert physical_boundary_summary([{"global": {}}]) is None
    sides = {
        "left": {"eligible": True, "position": 1., "confirmed": False, "error_px": 2., "error_cells": .2},
        "right": {"eligible": True, "position": None, "confirmed": False, "error_px": None, "error_cells": None},
        "top": {"eligible": False, "position": 2., "confirmed": True, "error_px": None, "error_cells": None},
        "bottom": {"eligible": True, "position": 3., "confirmed": True, "error_px": 1., "error_cells": .1},
    }
    result = physical_boundary_summary([{"global": {"physical_boundaries": sides}}])
    aggregate = result["aggregate"]
    assert (aggregate["eligible"], aggregate["recovered"], aggregate["confirmed"]) == (3, 2, 1)
    assert aggregate["recovery_rate"]["denominator"] == 3
    assert aggregate["confirmed_unobservable"] == 1
    assert aggregate["error_px"]["count"] == 2
    assert aggregate["error_px"]["mean"] == 1.5
    assert aggregate["confirmed_error_px"]["mean"] == 1
    assert result["by_side"]["top"]["error_px"]["mean"] is None


@pytest.mark.parametrize("strategy", ["d7.5", "d7.6", "boundary_aware", "joint_boundary"])
def test_global_strategy_is_explicit(monkeypatch, strategy):
    seen = []
    monkeypatch.setattr(evaluator, "decode_phase", lambda _: SimpleNamespace(hypotheses=(), reasons=(), status="missing"))
    def recognize(observations, shape, settings):
        seen.append(settings.strategy)
        return SimpleNamespace(accepted=False, reasons=(), geometry=None, experimental={}, boundaries={},
                               incomplete=True, measurements={})
    monkeypatch.setattr(evaluator, "recognize_global", recognize)
    record = evaluator.global_record({"known_box": [0, 0, 4, 4], "geometry": None}, np.zeros((9, 4, 4)), strategy)
    assert seen == [strategy]
    assert record["strategy"] == strategy


def test_fingerprint_deterministic():
    assert recognition_fingerprint() == recognition_fingerprint()


def test_joint_saved_coordinates_and_json_compatibility(monkeypatch):
    import json

    monkeypatch.setattr(evaluator, "decode_phase", lambda _: SimpleNamespace(hypotheses=(), reasons=(), status="missing"))
    hypothesis = {
        "indices": (1, 2, 3, 4),
        "edges": (1.25, 2.5, 9.25, 10.5),
        "rows": 2,
        "columns": 2,
        "occupancy_score": np.float64(.8),
    }
    result = SimpleNamespace(
        accepted=False,
        reasons=("incomplete",),
        geometry=SimpleNamespace(rows=2, columns=2),
        experimental={"reconstruction": {"hypothesis": hypothesis, "status": "complete", "tie_count": 1}},
        boundaries={"left": {"physical_position": 1.75, "confirmed": False}},
        incomplete=True,
        measurements={},
    )
    monkeypatch.setattr(evaluator, "recognize_global", lambda observations, shape, settings: result)
    metadata = {
        "known_box": [10, 20, 30, 40],
        "geometry": {"visible_box": [11.25, 22.5, 19.25, 30.5], "pitch_x": 4., "pitch_y": 4.},
        "complete": False,
    }
    record = evaluator.global_record(metadata, np.zeros((9, 40, 30)), "joint_boundary")
    joint = record["joint_boundary"]
    assert joint["candidate"]["indices"] == [1, 2, 3, 4]
    assert joint["candidate"]["edges"] == [11.25, 22.5, 19.25, 30.5]
    assert joint["accepted_dimensions"] is None
    assert joint["sides"]["left"]["physical_position"] == 11.75
    assert record["physical_boundaries"]["left"]["error_px"] == .5
    json.dumps(record, allow_nan=False)


def test_saved_overlay_uses_candidate_and_distinguishes_side_states():
    from unittest.mock import MagicMock
    from grid_geometry.evaluation.visualize import overlay_saved_global

    ax = MagicMock()
    record = {
        "accepted": False,
        "joint_boundary": {
            "candidate": {"edges": [10.25, 20.5, 30.25, 40.5]},
            "accepted_dimensions": None,
            "sides": {
                "left": {"physical_position": 11.5, "confirmed": True},
                "right": {"physical_position": 29.5, "confirmed": False},
                "top": {"physical_position": None, "confirmed": False},
            },
        },
    }
    overlay_saved_global(ax, record)
    patch = ax.add_patch.call_args.args[0]
    assert patch.get_xy() == (10.25, 20.5)
    assert patch.get_width() == 20
    assert ax.plot.call_count == 2
    assert ax.plot.call_args_list[0].kwargs["label"] == "saved confirmed physical side"
    assert ax.plot.call_args_list[1].kwargs["label"] == "saved unconfirmed physical side"
    historical = MagicMock()
    overlay_saved_global(historical, {"accepted": False})
    historical.add_patch.assert_not_called()
    historical.plot.assert_not_called()


def test_gallery_prints_saved_decision_without_reconstruction(capsys):
    from grid_geometry.evaluation.diagnostics import DiagnosticGallery

    records = [{
        "sample_id": "001",
        "local_accepted": False,
        "global": {
            "accepted": False,
            "correct": None,
            "strategy": "joint_boundary",
            "reasons": ["incomplete"],
            "joint_boundary": {
                "candidate": {"edges": [1, 2, 3, 4], "rows": 2, "columns": 2},
                "accepted_dimensions": None,
                "sides": {},
            },
        },
    }]
    gallery = DiagnosticGallery(None, records, {"001": {}}, "test", "cpu", visualize=False)
    gallery.show({"001": ["example"]})
    output = capsys.readouterr().out
    assert "joint_boundary" in output
    assert "global accepted=False" in output
    assert "accepted dimensions: None" in output
    assert gallery.model is None and not gallery.figures
