import json
from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from synthetic_scenes.sampling.board import resolution_cap, sample_cell_size, sample_target_pitch
from synthetic_scenes.sampling.constants.board import NATIVE_CELL_SIZE_DISTRIBUTION, TARGET_PITCH_DISTRIBUTION
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.legibility import ensure_native_cell_size
from synthetic_scenes.source_rejection import SourceRejected


@pytest.mark.parametrize("longest,cap", [(1, 64), (5, 64), (19, 64), (20, 48), (39, 48),
                                         (40, 32), (69, 32), (70, 24), (100, 24), (120, 24)])
def test_caps_and_endpoints(longest, cap):
    assert resolution_cap(1, longest) == resolution_cap(longest, 1) == cap
    policy = SamplingPolicy().board
    rng = Random(10)
    counts = Counter(sample_cell_size(rng, policy=policy, rows=1, columns=longest)["cell_size"]
                     for _ in range(20000))
    assert set(counts) == set(range(10, cap + 1))
    totals = [sum(counts[n] for n in range(lo, hi + (hi == cap)))
              for lo, hi in NATIVE_CELL_SIZE_DISTRIBUTION if lo >= 10 and hi <= cap]
    assert max(totals) / min(totals) < 1.1
    assert counts[cap] < counts[cap - 1] * 1.4


@pytest.mark.parametrize("mode,minimum", [("safe", 10), ("extended", 8)])
def test_optional_pitch(mode, minimum):
    policy = SamplingPolicy()
    rng = Random(42)
    assert sample_target_pitch(rng, policy=policy, rows=10, columns=10) is None
    assert rng.getstate() == Random(42).getstate()
    policy = replace(policy, board=getattr(type(policy.board), mode)(target_pitch=True),
                     capture=replace(policy.capture, resize_probability=0),
                     legibility=replace(policy.legibility, min_glyph_height=None))
    assert SamplingPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    for longest, cap in [(19, 64), (39, 48), (69, 32), (100, 24)]:
        draws = [sample_target_pitch(rng, policy=policy, rows=5, columns=longest) for _ in range(10000)]
        assert minimum <= min(draws) < minimum + .1
        assert cap - .2 < max(draws) <= cap
        totals = [sum(lo <= x < hi for x in draws) for lo, hi in TARGET_PITCH_DISTRIBUTION
                  if lo >= minimum and hi <= cap]
        assert max(totals) / min(totals) < 1.15


def test_glyph_retry_preserves_appearance(monkeypatch):
    from synthetic_scenes.minesweeper import renderer
    appearance = dict(cell_size=10, zoom=1., font_family="face", bold=True)
    game = dict(rows=70, columns=8, appearance=appearance)
    sampled = dict(minimum_glyph_height=8.)
    monkeypatch.setattr(renderer, "glyph_diagnostics", lambda a, size, h: {"minimum_met": size >= 15})
    ensure_native_cell_size(game, sampled, rng=Random(42))
    assert appearance == dict(cell_size=15, zoom=1., font_family="face", bold=True)
    assert sampled["native_cell_size_adjustment"]["glyph_checks"] == 6
    monkeypatch.setattr(renderer, "glyph_diagnostics", lambda *args: {"minimum_met": False})
    with pytest.raises(SourceRejected, match="24") as error:
        ensure_native_cell_size(game, sampled, rng=Random(42))
    assert error.value.glyph_checks == 10


def test_fitted_size_rechecks_native_body_and_font(monkeypatch):
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.sampling.legibility import validate_fitted_size

    monkeypatch.setattr(renderer, "glyph_diagnostics", lambda a, size, h: {"minimum_met": size >= 14})
    with pytest.raises(SourceRejected, match="Fitted native"):
        validate_fitted_size({"zoom": .5}, 18, None, cap=24)
    with pytest.raises(SourceRejected, match="Fitted native"):
        validate_fitted_size({"zoom": 1.}, 13, 8., cap=24)
    validate_fitted_size({"zoom": 1.}, 14, 8., cap=24)
    validate_fitted_size({"zoom": 1.}, 12, None, cap=24, display_scale=2.)
    with pytest.raises(SourceRejected, match="26px outside 10–24px"):
        validate_fitted_size({"zoom": 1.}, 13, None, cap=24, display_scale=2.)


def test_capture_without_pitch_preserves_physical_grid():
    from PIL import Image
    from synthetic_scenes.pitch_capture import capture_grid
    from synthetic_scenes.sampling.capture import sample_capture

    rng = Random(19)
    policy = SamplingPolicy()
    capture = sample_capture(rng, policy=replace(policy.capture, resize_probability=0))
    sampled = {"capture": capture["parameters"], "metadata": {"capture": capture["metadata"]}}
    image = Image.new("RGB", (59, 59))
    board = {"rows": 5, "columns": 5, "style_parameters": {"gap": 1, "pitch_x": 12, "pitch_y": 12},
             "boxes": {"grid": (0, 0, 59, 59)}}
    result, annotations, target = capture_grid(
        image, {"size": image.size, "boards": [board]}, rng=rng, policy=policy,
        sampled=sampled, budget={"max_dimension": 100, "max_pixels": 10000})
    assert target is None and result.size == image.size
    assert annotations["boards"][0]["boxes"]["grid"] == (0, 0, 59, 59)
    assert len(annotations["augmentations"]) == 1


def test_zoom_filters_sizes_without_clamping_to_cap():
    rng = Random(19)
    sizes = []
    for _ in range(1000):
        game = dict(rows=100, columns=10, appearance=dict(cell_size=24, zoom=2.))
        ensure_native_cell_size(game, dict(minimum_glyph_height=None), rng=rng)
        sizes.append(game["appearance"]["cell_size"])
    assert set(sizes) == {10, 11, 12}
    assert 400 < sizes.count(12) < 600


@pytest.mark.parametrize("probability", [.01, 1.])
def test_pitch_excludes_random_resize_on_construction_and_restore(probability):
    policy = SamplingPolicy(capture={"resize_probability": probability})
    with pytest.raises(ValueError, match="disabled ordinary resizing"):
        replace(policy, board=replace(policy.board, target_pitch=True))
    saved = policy.to_dict()
    saved["board"]["target_pitch"] = True
    with pytest.raises(ValueError, match="disabled ordinary resizing"):
        SamplingPolicy.from_dict(saved)


@pytest.mark.parametrize("target,method", [(10., "mipmap"), (24., "bicubic")])
def test_pitch_alone_selects_direction_and_preserves_adjustments(monkeypatch, target, method):
    from PIL import Image
    from synthetic_scenes import pitch_capture
    from synthetic_scenes.sampling.capture import sample_capture

    policy = SamplingPolicy(board={"target_pitch": True},
                            capture={"resize_probability": 0., "resize_range": (.5, .5),
                                     "upsampling_weights": {"bicubic": 1}, "downsampling_weights": {"mipmap": 1}})
    rng = Random(42)
    capture = sample_capture(rng, policy=policy.capture)
    assert capture["parameters"]["resize_factor"] == 1.
    sampled = {"capture": capture["parameters"], "metadata": {"capture": capture["metadata"]}}
    adjustments = {key: capture["metadata"][key] for key in ("brightness", "contrast", "blur", "jpeg_quality")}
    monkeypatch.setattr(pitch_capture, "sample_target_pitch", lambda *args, **kwargs: target)
    image = Image.new("RGB", (60, 60))
    board = {"rows": 5, "columns": 5, "style_parameters": {"gap": 0, "pitch_x": 12, "pitch_y": 12},
             "boxes": {"grid": (0, 0, 60, 60)}}
    result, annotations, _ = pitch_capture.capture_grid(
        image, {"size": image.size, "boards": [board]}, rng=rng, policy=policy,
        sampled=sampled, budget={"max_dimension": 200, "max_pixels": 40000})
    assert result.size == (5 * target, 5 * target)
    assert len(annotations["augmentations"]) == 1
    assert annotations["augmentations"][0] == {
        **adjustments, "resize_factor": target / 12, "resampling": method,
        "actual_scale": (target / 12, target / 12)}


def test_custom_resolution_policy_and_fitting():
    from synthetic_scenes.sampling.legibility import validate_fitted_size
    from synthetic_scenes.sampling.policies.board import BoardPolicy
    from synthetic_scenes.sampling.policies.legibility import LegibilityPolicy

    distribution = {"wide": {"weight": 1, "range": (15, 30)},
                    "short": {"weight": 1, "range": (5, 14)}}
    board = BoardPolicy(board_dimension_distribution=distribution, resolution_caps={"short": 32, "wide": 24},
                        min_native_cell_size=12, min_target_pitch=12.5, target_pitch=True)
    policy = SamplingPolicy(board=board, capture={"resize_probability": 0},
                            legibility=LegibilityPolicy(min_glyph_height=9.))
    restored = SamplingPolicy.from_dict(json.loads(json.dumps(policy.to_dict())))
    assert restored == policy
    assert restored.board.resolution_caps == {"short": 32, "wide": 24}
    assert restored.legibility.min_glyph_height == 9.
    assert resolution_cap(14, 5, policy=board) == 32
    assert resolution_cap(5, 15, policy=board) == 24
    rng = Random(42)
    for _ in range(100):
        assert 16 <= sample_target_pitch(rng, policy=policy, rows=15, columns=5) <= 24
        assert 12 <= sample_cell_size(rng, policy=board, rows=15, columns=5)["cell_size"] <= 24
    for size in (11, 25):
        with pytest.raises(SourceRejected):
            validate_fitted_size({}, size, None, cap=24, board_policy=board)
    for size in (12, 24):
        validate_fitted_size({}, size, None, cap=24, board_policy=board)
    with pytest.raises(ValueError, match="categories"):
        BoardPolicy(board_dimension_distribution=distribution)


@pytest.mark.parametrize("minimum", [True, 0, -1, float("nan"), float("inf"), 17, "12"])
def test_invalid_pitch_minimum(minimum):
    with pytest.raises(ValueError):
        replace(SamplingPolicy().board, min_target_pitch=minimum)

@pytest.mark.parametrize("branch,cap", [("beginner", 64), ("intermediate", 64), ("expert", 48), ("variable", 24)])
def test_sampled_board_uses_actual_longest_dimension(branch, cap):
    from synthetic_scenes.sampling.board import sample_board

    board = replace(SamplingPolicy().board, board_size_weights={branch: 1})
    rng = Random(42)
    for _ in range(50):
        result = sample_board(rng, board_count=1, policy=board, min_dimension=70 if branch == "variable" else None)
        assert resolution_cap(result["rows"], result["columns"], policy=board) == cap
        assert 10 <= result["cell_size"] <= cap


def test_custom_bands_survive_round_trip():
    board = replace(SamplingPolicy().board, min_native_cell_size=12, min_target_pitch=12,
                    native_cell_size_distribution={(12, 24): 7, (24, 32): 0, (32, 48): 3},
                    target_pitch_distribution={(12, 16): 2, (16, 24): 8, (24, 32): 1})
    assert type(board).from_dict(json.loads(json.dumps(board.to_dict()))) == board
    assert not board.safe().target_pitch and not board.extended().target_pitch
    with pytest.raises(ValueError, match="Overlapping"):
        replace(board, native_cell_size_distribution={(12, 20): 1, (16, 24): 1})


def test_independent_weighted_distributions():
    assert set(NATIVE_CELL_SIZE_DISTRIBUTION.values()) == {10}
    assert set(TARGET_PITCH_DISTRIBUTION.values()) == {10}
    board = replace(SamplingPolicy().board, target_pitch=True,
                    native_cell_size_distribution={(10, 12): 3, (12, 16): 0, (16, 24): 1, (24, 32): 100},
                    target_pitch_distribution={(10, 12): 1, (12, 16): 4, (16, 24): 0, (24, 32): 100})
    policy = SamplingPolicy(board=board, capture={"resize_probability": 0})
    saved = json.loads(json.dumps(policy.to_dict()))
    assert saved["board"]["native_cell_size_distribution"][0] == [[10, 12], 3]
    assert saved["board"]["target_pitch_distribution"][0] == [[10, 12], 1]
    assert SamplingPolicy.from_dict(saved) == policy
    rng = Random(21)
    native = [sample_cell_size(rng, policy=board, rows=70, columns=5)["cell_size"] for _ in range(10000)]
    pitch = [sample_target_pitch(rng, policy=policy, rows=70, columns=5) for _ in range(10000)]
    assert set(native) == {10, 11, *range(16, 25)}
    assert all(10 <= x <= 16 for x in pitch)
    assert sum(x < 12 for x in native) / len(native) == pytest.approx(.75, abs=.02)
    assert sum(x < 12 for x in pitch) / len(pitch) == pytest.approx(.20, abs=.02)


@pytest.mark.parametrize("field", ["native_cell_size_distribution", "target_pitch_distribution"])
@pytest.mark.parametrize("weight", [-1, True, float("nan"), float("inf"), 0])
def test_invalid_resolution_weights(field, weight):
    with pytest.raises(ValueError):
        replace(SamplingPolicy().board, **{field: {(10, 12): weight}})


@pytest.mark.parametrize("field", ["native_cell_size_distribution", "target_pitch_distribution"])
def test_no_positive_band_under_smallest_cap(field):
    with pytest.raises(ValueError, match="eligible"):
        replace(SamplingPolicy().board, **{field: {(10, 24): 0, (24, 32): 10}})


def test_zoom_excludes_all_positive_native_bands():
    board = replace(SamplingPolicy().board, native_cell_size_distribution={(16, 24): 10, (10, 16): 0})
    game = dict(rows=70, columns=8, appearance=dict(cell_size=18, zoom=2.))
    with pytest.raises(SourceRejected, match="zoom limits"):
        ensure_native_cell_size(game, dict(minimum_glyph_height=None), rng=Random(42), board_policy=board)


@pytest.mark.parametrize("method", ["nearest", "bilinear", "bicubic", "lanczos", "mipmap"])
def test_padded_fractional_capture_geometry(monkeypatch, method):
    from PIL import Image
    from synthetic_scenes import pitch_capture
    from synthetic_scenes.sampling.capture import sample_capture

    policy = SamplingPolicy(board={"target_pitch": True},
                            capture={"resize_probability": 0, "downsampling_weights": {method: 1}})
    rng = Random(42)
    capture = sample_capture(rng, policy=policy.capture)
    sampled = {"capture": capture["parameters"], "metadata": {"capture": capture["metadata"]}}
    monkeypatch.setattr(pitch_capture, "sample_target_pitch", lambda *args, **kwargs: 8.3)
    image = Image.new("RGB", (57, 33))
    board = {"rows": 3, "columns": 5, "style": "microsoft",
             "style_parameters": {"gap": 3, "pitch_x": 12, "pitch_y": 12},
             "boxes": {"grid": (0, 0, 57, 33)}, "cell_boxes": [[(0, 0, 9, 9)]]}
    result, meta, target = pitch_capture.capture_grid(
        image, {"size": image.size, "boards": [board]}, rng=rng, policy=policy,
        sampled=sampled, budget={"max_dimension": 200, "max_pixels": 40000})
    assert target == 8.3 and result.size == (42, 26)
    sx, sy = 42 / 61, 26 / 37
    assert meta["augmentations"][0]["actual_scale"] == (sx, sy)
    assert meta["augmentations"][0]["resampling"] == sampled["metadata"]["capture"]["resampling"] == method
    captured, = meta["boards"]
    assert captured["boxes"]["grid"] == pytest.approx((2*sx, 2*sy, 59*sx, 35*sy))
    assert captured["grid_origin"] == pytest.approx((.5*sx, .5*sy))
    assert captured["x_edges"] == pytest.approx([(.5 + i*12)*sx for i in range(6)])
    assert captured["y_edges"] == pytest.approx([(.5 + i*12)*sy for i in range(4)])
    assert captured["cell_boxes"][0][0] == pytest.approx((2*sx, 2*sy, 11*sx, 11*sy))
