import json
from collections import Counter
from dataclasses import replace
from random import Random

import pytest

from synthetic_scenes.sampling.board import resolution_cap, sample_cell_size, sample_target_pitch
from synthetic_scenes.sampling.constants.board import RESOLUTION_BANDS
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.legibility import ensure_native_size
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
              for lo, hi in RESOLUTION_BANDS if lo >= 10 and hi <= cap]
    assert max(totals) / min(totals) < 1.1
    assert counts[cap] < counts[cap - 1] * 1.4


@pytest.mark.parametrize("mode,minimum", [("safe", 10), ("extended", 8)])
def test_optional_pitch(mode, minimum):
    policy = SamplingPolicy()
    rng = Random(42)
    assert sample_target_pitch(rng, policy=policy, rows=10, columns=10) is None
    assert rng.getstate() == Random(42).getstate()
    policy = replace(policy, board=replace(policy.board, target_pitch=True),
                     capture=replace(policy.capture, resize_probability=0),
                     legibility=replace(policy.legibility, glyph_mode=mode, probability=0))
    assert SamplingPolicy.from_dict(json.loads(json.dumps(policy.to_dict()))) == policy
    for longest, cap in [(19, 64), (39, 48), (69, 32), (100, 24)]:
        draws = [sample_target_pitch(rng, policy=policy, rows=5, columns=longest) for _ in range(10000)]
        assert minimum <= min(draws) < minimum + .1
        assert cap - .2 < max(draws) <= cap
        totals = [sum(lo <= x < hi for x in draws) for lo, hi in RESOLUTION_BANDS
                  if lo >= minimum and hi <= cap]
        assert max(totals) / min(totals) < 1.15


def test_glyph_retry_preserves_appearance(monkeypatch):
    from synthetic_scenes.minesweeper import renderer
    appearance = dict(cell_size=10, zoom=1., font_family="face", bold=True)
    game = dict(rows=70, columns=8, appearance=appearance)
    sampled = dict(minimum_glyph_height=8.)
    monkeypatch.setattr(renderer, "glyph_diagnostics", lambda a, size, h: {"minimum_met": size >= 15})
    ensure_native_size(game, sampled, rng=Random(42))
    assert appearance == dict(cell_size=15, zoom=1., font_family="face", bold=True)
    assert sampled["native_size_adjustment"]["glyph_checks"] == 6
    monkeypatch.setattr(renderer, "glyph_diagnostics", lambda *args: {"minimum_met": False})
    with pytest.raises(SourceRejected, match="24") as error:
        ensure_native_size(game, sampled, rng=Random(42))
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
        ensure_native_size(game, dict(minimum_glyph_height=None), rng=rng)
        sizes.append(game["appearance"]["cell_size"])
    assert set(sizes) == {10, 11, 12}
    assert 400 < sizes.count(12) < 600


@pytest.mark.parametrize("probability", [.01, 1.])
def test_pitch_excludes_random_resize_on_construction_and_restore(probability):
    policy = SamplingPolicy(legibility={"glyph_mode": "safe"}, capture={"resize_probability": probability})
    with pytest.raises(ValueError, match="disabled ordinary resizing"):
        replace(policy, board=replace(policy.board, target_pitch=True))
    saved = policy.to_dict()
    saved["board"]["target_pitch"] = True
    with pytest.raises(ValueError, match="disabled ordinary resizing"):
        SamplingPolicy.from_dict(saved)


@pytest.mark.parametrize("target,method", [(10., "BOX"), (24., "BICUBIC")])
def test_pitch_alone_selects_direction_and_preserves_adjustments(monkeypatch, target, method):
    from PIL import Image
    from synthetic_scenes import pitch_capture
    from synthetic_scenes.sampling.capture import sample_capture

    policy = SamplingPolicy(board={"target_pitch": True}, legibility={"glyph_mode": "safe"},
                            capture={"resize_probability": 0., "resize_range": (.5, .5),
                                     "upsampling_weights": {"BICUBIC": 1}, "downsampling_weights": {"BOX": 1}})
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
