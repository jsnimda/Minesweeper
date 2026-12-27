"""Font sampling uses the inventory and locally resolved or supplied faces."""
from random import Random

import pytest

from synthetic_scenes.sampling.appearance.font import sample_font
from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, pool_families
from synthetic_scenes.sampling.policies.appearance.font import FontPolicy


def faces_for(split, category="sans_serif", weights=(False, True)):
    return {family: weights for pool in FONT_POOL_ELIGIBILITY[split]
            for family in pool_families(pool, category)}


def test_default_mode_delegates_to_renderer():
    rng = Random(3)
    state = rng.getstate()
    assert sample_font(rng, mode="default", split="train", faces=None, policy=FontPolicy()) == {}
    assert rng.getstate() == state


@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_split_isolation_and_uniform_family_selection(split, pool):
    faces = faces_for(pool)
    policy = FontPolicy(font_category_weights={"sans_serif": 1})
    rng = Random(19)
    draws = [sample_font(rng, mode="mixed", split=split, faces=faces, policy=policy)["font_family"]
             for _ in range(5000)]
    assert set(draws) == set(faces)
    expected = len(draws) / len(faces)
    assert all(abs(draws.count(family) - expected) < expected * .35 for family in faces)


def test_categories_follow_configured_weights():
    faces = {**faces_for("training", "sans_serif"), **faces_for("training", "pixel")}
    policy = FontPolicy(font_category_weights={"sans_serif": 1, "pixel": 3})
    rng = Random(41)
    draws = [sample_font(rng, mode="mixed", split="train", faces=faces, policy=policy)["font_family"]
             for _ in range(2000)]
    pixel = set(faces_for("training", "pixel"))
    assert 1400 < sum(family in pixel for family in draws) < 1600


def test_weights_transformations_and_reproducibility():
    policy = FontPolicy(font_category_weights={"sans_serif": 1}, font_bold_probability=1,
                        font_scale_range=[.7, .7], font_distortion_probability=1,
                        font_sx_range=(.9, .9), font_sy_range=(1.1, 1.1),
                        font_displacement_probability=1, font_dx_range=(.02, .02), font_dy_range=(-.03, -.03))
    faces = faces_for("training", weights=(False,))
    def draw(seed):
        rng = Random(seed)
        return [sample_font(rng, mode="mixed", split="train", faces=faces, policy=policy) for _ in range(20)]
    assert draw(12) == draw(12)
    assert all((item["bold"], item["font_scale"], item["font_sx"], item["font_sy"], item["font_dx"], item["font_dy"])
               == (False, .7, .9, 1.1, .02, -.03) for item in draw(12))
    both = faces_for("training")
    assert sample_font(Random(2), mode="mixed", split="train", faces=both, policy=policy)["bold"] is True
    neutral = FontPolicy(font_category_weights={"sans_serif": 1}, font_bold_probability=0,
                         font_distortion_probability=0, font_displacement_probability=0)
    result = sample_font(Random(2), mode="mixed", split="train", faces=both, policy=neutral)
    assert result["bold"] is False
    assert not {"font_sx", "font_sy", "font_dx", "font_dy"} & result.keys()


def test_unprepared_or_invalid_faces_fail():
    policy = FontPolicy(font_category_weights={"sans_serif": 1})
    with pytest.raises(ValueError, match="Missing prepared"):
        sample_font(Random(2), mode="mixed", split="train", faces={}, policy=policy)
    with pytest.raises(ValueError, match="Invalid supported"):
        sample_font(Random(2), mode="mixed", split="train", faces=faces_for("training", weights=()), policy=policy)
    with pytest.raises(ValueError, match="Unknown split"):
        sample_font(Random(2), mode="mixed", split="validation", faces={}, policy=policy)


@pytest.mark.parametrize("kwargs", [
    {"font_category_weights": {"unknown": 1}}, {"font_category_weights": {"pixel": 0}},
    {"font_bold_probability": True}, {"font_distortion_probability": float("nan")},
    {"font_scale_range": (.2, .8)}, {"font_scale_range": (.8, .7)},
    {"font_sx_range": (0, 1)}, {"font_sy_range": (1, float("inf"))},
    {"font_dx_range": (1, -1)}, {"font_dy_range": (False, 1)},
])
def test_invalid_policy(kwargs):
    with pytest.raises(ValueError):
        FontPolicy(**kwargs)


@pytest.mark.parametrize("available,expected", [((False,), False), ((True,), True), ((False, True), True)])
def test_local_face_resolution_preserves_weight_choices(monkeypatch, available, expected):
    from synthetic_scenes.sampling.appearance import font
    calls = []
    def resolve(family, bold):
        calls.append((family, bold))
        return object() if bold in available else None
    monkeypatch.setattr(font, "local_typeface_for", resolve)
    policy = FontPolicy(font_category_weights={"sans_serif": 1}, font_bold_probability=1)
    result = sample_font(Random(2), mode="mixed", split="train", policy=policy)
    assert result["bold"] is expected
    assert calls == [(result["font_family"], False), (result["font_family"], True)]
    explicit = faces_for("training", weights=available)
    assert result == sample_font(Random(2), mode="mixed", split="train", faces=explicit, policy=policy)


def test_missing_local_faces_fail_without_fallback(monkeypatch):
    from synthetic_scenes.sampling.appearance import font
    monkeypatch.setattr(font, "local_typeface_for", lambda family, bold: None)
    with pytest.raises(ValueError, match="No supported regular or bold face"):
        sample_font(Random(2), mode="mixed", split="train", policy=FontPolicy())


@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_local_resolution_uses_split_pool_and_is_deterministic(monkeypatch, split, pool):
    from synthetic_scenes.sampling.appearance import font
    monkeypatch.setattr(font, "local_typeface_for", lambda family, bold: object())
    policy = FontPolicy(font_category_weights={"sans_serif": 1})
    def draw():
        rng = Random(23)
        return [sample_font(rng, mode="mixed", split=split, policy=policy) for _ in range(20)]
    first = draw()
    assert first == draw()
    assert all(item["font_family"] in faces_for(pool) for item in first)


def test_production_draws_match_pre_expansion_baseline():
    import hashlib

    from synthetic_scenes.assets.fonts.google import FONT_FAMILIES

    faces = {name: (False, True) for groups in FONT_FAMILIES.values()
             for families in groups.values() for name in families}
    rng = Random(42)
    policy = FontPolicy()
    draws = [sample_font(rng, mode="mixed", split=split, faces=faces, policy=policy)
             for split in ("train", "val", "test") for _ in range(1000)]
    assert hashlib.sha256(repr(draws).encode()).hexdigest() == (
        "33d33914ecf764fb2710aeff118f0b24e3bbe32f2928c59704e8e339a7260ec8"
    )
