"""Joint strategy integration with controlled exact target fields."""
from dataclasses import replace

import numpy as np
import pytest

from grid_geometry.dataset.targets import PhaseGeometry, phase_targets
from grid_geometry.recognition.decoder import AxisExtent, FrequencyCandidate, GridHypothesis
from grid_geometry.recognition.global_geometry import GlobalSettings, RectangularSettings, recognize_global
from grid_geometry.recognition.tiles import TileObservation


def scene():
    geometry = PhaseGeometry(16.25, 16.25, 8, 8, (16.75, 16.75, 48.75, 48.75))
    fields, mask, known = phase_targets((64, 64), geometry)
    fields[:4, ~mask] = 0
    fields[:, ~known] = 0
    x = AxisExtent(16.25, 8, 4, 16.75, 48.75, False, False)
    y = AxisExtent(16.25, 8, 4, 16.75, 48.75, False, False)
    h = GridHypothesis(x, y, FrequencyCandidate(8, .25, 1, 1),
                       FrequencyCandidate(8, .25, 1, 1), 1, 0, 1)
    return TileObservation((0, 0, 64, 64), h, True, fields=fields), fields


def test_strategy_dispatch_avoids_legacy_reconstruction(monkeypatch):
    from grid_geometry.recognition import global_geometry
    observation, _ = scene()
    def forbidden(*args, **kwargs):
        raise AssertionError("legacy baseline was called")
    monkeypatch.setattr(global_geometry, "_recognize_baseline", forbidden)
    result = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert result.strategy == "joint_boundary"
    assert result.geometry is not None
    assert result.geometry.x_indices == (2, 6)
    assert result.geometry.y_indices == (2, 6)
    assert result.accepted, result.reasons
    assert all(result.boundaries[s]["confirmed"] for s in ("left", "right", "top", "bottom"))
    assert result.boundaries["left"]["physical_position"] != result.geometry.x_edges[0]
    assert GlobalSettings().strategy == "d7.5"
    with pytest.raises(ValueError):
        GlobalSettings(strategy="unsupported")


def test_missing_and_misdirected_boundary_channels_reject_but_keep_candidate():
    observation, fields = scene()
    for maps in (np.zeros_like(fields[5:]), fields[[6, 5, 8, 7]]):
        altered = fields.copy()
        altered[5:] = maps
        result = recognize_global([replace(observation, fields=altered)], (64, 64), GlobalSettings(strategy="joint_boundary"))
        assert not result.accepted
        assert result.geometry is not None
        assert any(not side["confirmed"] for side in result.boundaries.values())


def test_unknown_exterior_and_negative_observation():
    observation, fields = scene()
    known = np.zeros((64, 64), dtype=bool)
    known[16:49, 16:49] = True
    unknown = TileObservation((0, 0, 64, 64), None, False, fields=fields, known_mask=known)
    result = recognize_global([observation, unknown], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert result.lattice is not None
    negative = TileObservation((0, 0, 64, 64), None, False, fields=np.zeros((9, 64, 64)))
    result = recognize_global([negative], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted and result.geometry is None
    assert "no valid local lattice" in result.reasons


def test_work_limit_never_accepts():
    observation, _ = scene()
    settings = GlobalSettings(strategy="joint_boundary", rectangular=RectangularSettings(max_search_work=10))
    result = recognize_global([observation], (64, 64), settings)
    assert not result.accepted
    assert result.geometry is None
    assert any("work" in reason or "evidence" in reason for reason in result.reasons)


def test_overlapping_tiles_use_same_joint_path():
    observation, fields = scene()
    second = TileObservation((0, 0, 64, 64), observation.hypothesis, True, fields=fields.copy())
    one = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    two = recognize_global([observation, second], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert one.accepted == two.accepted
    assert one.geometry.x_indices == two.geometry.x_indices
    assert one.geometry.y_indices == two.geometry.y_indices
    np.testing.assert_allclose(one.occupancy, two.occupancy)


def test_partial_observation_keeps_geometry_without_complete_acceptance():
    observation, fields = scene()
    partial = TileObservation((0, 0, 40, 40), observation.hypothesis, True, fields=fields[:, :40, :40].copy())
    result = recognize_global([partial], (40, 40), GlobalSettings(strategy="joint_boundary"))
    assert result.geometry is not None
    assert not result.accepted
    assert result.incomplete or any(not side["confirmed"] for side in result.boundaries.values())


def test_ambiguous_and_invalid_lattice_rejected(monkeypatch):
    from grid_geometry.recognition import global_geometry
    from grid_geometry.recognition.tiles import LatticeConsensus
    observation, _ = scene()
    ambiguous = LatticeConsensus(8, 8, .25, .25, (0,), (), True, 0, 0)
    monkeypatch.setattr(global_geometry, "consensus", lambda _: ambiguous)
    result = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted
    assert "competing lattice hypotheses" in result.reasons
    monkeypatch.setattr(global_geometry, "consensus", lambda _: replace(ambiguous, pitch_x=float("nan")))
    result = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted
    assert "invalid lattice" in result.reasons


def test_short_boundary_response_does_not_confirm_full_side():
    observation, fields = scene()
    altered = fields.copy()
    altered[6] = 0
    altered[6, 18:23, 48] = 1
    result = recognize_global([replace(observation, fields=altered)], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted
    assert result.geometry is not None
    assert not result.boundaries["right"]["confirmed"]


def test_source_side_transform_uses_axis_scale_and_crop_offset():
    from types import SimpleNamespace
    from grid_geometry.recognition.adaptive_recognition import _screen_physical_sides

    transform = SimpleNamespace(scale_x=.5, scale_y=.25)
    boundaries = {
        "left": {"physical_position": 10.5, "confirmed": True},
        "top": {"physical_position": 8.5, "confirmed": False},
        "right": {"physical_position": None, "confirmed": False},
    }
    converted = _screen_physical_sides(boundaries, transform, (100, 200, 300, 400))
    assert converted["left"]["physical_position"] == pytest.approx(121)
    assert converted["top"]["physical_position"] == pytest.approx(234)
    assert converted["right"]["physical_position"] is None
    assert boundaries["left"]["physical_position"] == 10.5


def test_conflicting_boundary_cannot_override_observed_occupancy(monkeypatch):
    """Validate a real competing hypothesis whose right side cuts occupied cells."""
    from grid_geometry.recognition import global_geometry, joint_validation
    from grid_geometry.recognition.tiles import LatticeConsensus

    fields = np.zeros((9, 64, 64), dtype=np.float32)
    fields[4, 16:48, 16:48] = 1
    fields[5, 16:48, 16] = 1
    fields[6, 16:48, 32] = 1
    fields[7, 16, 16:48] = 1
    fields[8, 48, 16:48] = 1
    observation = TileObservation((0, 0, 64, 64), None, False, fields=fields)
    lattice = LatticeConsensus(8, 8, 0, 0, (0,), (), False, 0, 0)
    monkeypatch.setattr(global_geometry, "consensus", lambda _: lattice)
    actual_reconstruct = joint_validation.reconstruct
    captured = {}

    def select_competing(evidence, **kwargs):
        result = actual_reconstruct(evidence, **kwargs)
        competing = result.side_alternatives["right"]
        assert result.hypothesis.indices == (2, 2, 6, 6)
        assert competing.indices == (2, 2, 4, 6)
        assert competing.sides["right"].probability == pytest.approx(1)
        assert competing.sides["right"].transition == pytest.approx(0)
        assert competing.unexplained_exterior_occupancy > 0
        captured["winner"] = result.hypothesis
        return replace(result, hypothesis=competing, alternative=result.hypothesis, tie_count=1)

    monkeypatch.setattr(joint_validation, "reconstruct", select_competing)
    result = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted
    assert not result.incomplete
    assert result.geometry.x_indices == (2, 4)
    assert result.geometry.y_indices == (2, 6)
    side = result.boundaries["right"]
    assert side["state"] == "conflicting occupancy continuation"
    assert side["exterior_supported_count"] == side["observable_segments"] == 4
    assert side["probability"] == pytest.approx(1)
    assert "right conflicting occupancy continuation" in result.reasons
    diagnostic = result.experimental["reconstruction"]
    assert diagnostic["hypothesis"]["indices"] == (2, 2, 4, 6)
    assert diagnostic["alternative"]["indices"] == captured["winner"].indices
    assert diagnostic["hypothesis"]["unexplained_exterior_occupancy"] > 0


def test_observed_tied_rectangles_keep_candidate_and_reject_acceptance(monkeypatch):
    """Make an exact tie between real, distinctly indexed reconstructed candidates."""
    from grid_geometry.recognition import joint_validation

    observation, _ = scene()
    actual_reconstruct = joint_validation.reconstruct

    def tied_reconstruction(evidence, **kwargs):
        result = actual_reconstruct(evidence, **kwargs)
        best = result.hypothesis
        other = result.alternative
        assert best is not None and other is not None
        assert best.indices != other.indices
        assert other.interior_observed_area > 0
        tied = replace(other, score=best.score)
        return replace(result, alternative=tied, score_margin=0., tie_count=2)

    monkeypatch.setattr(joint_validation, "reconstruct", tied_reconstruction)
    result = recognize_global([observation], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert result.geometry is not None
    assert not result.accepted
    assert not result.incomplete
    assert "tied competing geometry" in result.reasons
    diagnostic = result.experimental["reconstruction"]
    assert diagnostic["tie_count"] == 2
    assert diagnostic["score_margin"] == 0
    assert diagnostic["hypothesis"]["indices"] != diagnostic["alternative"]["indices"]
    assert diagnostic["hypothesis"]["score"] == diagnostic["alternative"]["score"]
    assert result.geometry.x_indices == (diagnostic["hypothesis"]["indices"][0], diagnostic["hypothesis"]["indices"][2])


def test_unknown_extent_remains_incomplete_even_with_competing_candidate(monkeypatch):
    from grid_geometry.recognition import global_geometry, joint_validation
    from grid_geometry.recognition.tiles import LatticeConsensus

    observation, fields = scene()
    known = np.zeros((64, 64), dtype=bool)
    known[:, :48] = True
    partial = TileObservation((0, 0, 64, 64), None, False, fields=fields, known_mask=known)
    lattice = LatticeConsensus(8, 8, .25, .25, (0,), (), False, 0, 0)
    monkeypatch.setattr(global_geometry, "consensus", lambda _: lattice)
    original = joint_validation.reconstruct

    def tied_partial(evidence, **kwargs):
        result = original(evidence, **kwargs)
        best = result.hypothesis
        assert best is not None
        assert best.indices[2] == 6
        left, top, right, bottom = best.indices
        alternative = replace(
            best,
            indices=(left, top, right + 1, bottom),
            edges=(best.edges[0], best.edges[1], best.edges[2] + 8, best.edges[3]),
            columns=best.columns + 1,
        )
        return replace(result, alternative=alternative, score_margin=0., tie_count=2)

    monkeypatch.setattr(joint_validation, "reconstruct", tied_partial)
    result = recognize_global([partial], (64, 64), GlobalSettings(strategy="joint_boundary"))
    assert not result.accepted
    assert result.geometry is not None
    assert result.incomplete
    assert "tied competing geometry" in result.reasons
    diagnostic = result.experimental["reconstruction"]
    assert diagnostic["alternative"]["indices"][2] == diagnostic["hypothesis"]["indices"][2] + 1
    assert not known[:, 48:].any()
    assert any(side["state"] == "unobservable termination" for side in result.boundaries.values())
