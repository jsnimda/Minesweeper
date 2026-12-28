"""Font sampling uses the inventory and locally resolved or supplied faces."""
from collections import Counter
from random import Random

import pytest

from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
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


@pytest.mark.parametrize("factory", [FontPolicy.safe, FontPolicy.extended])
@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_policy_split_membership(factory, split, pool):
    import json
    from dataclasses import asdict

    from synthetic_scenes.sampling.constants.appearance.font import FONT_POOLS

    policy = factory()
    assert FontPolicy(**json.loads(json.dumps(asdict(policy)))) == policy
    assert FONT_POOL_ELIGIBILITY[pool] == ("shared", pool)
    eligible = set(FONT_POOLS["shared"]) | set(FONT_POOLS[pool])
    for category, weight in policy.font_category_weights.items():
        if not weight:
            continue
        names = {name for group in FONT_FAMILIES[category].values() for name in group} & eligible
        assert names
        assert set(faces_for(pool, category)) == names
    faces = {name: (False, True) for names in FONT_POOLS.values() for name in names}
    rng = Random(42)
    observed = set()
    for _ in range(5000):
        draw = sample_font(rng, mode="mixed", split=split, faces=faces, policy=policy)
        observed.add((draw["font_family"], draw["bold"]))
    assert observed == {(name, bold) for category, weight in policy.font_category_weights.items()
                        if weight for name in faces_for(pool, category) for bold in (False, True)}


def test_named_font_configurations():
    safe = FontPolicy.safe()
    extended = FontPolicy.extended()
    assert safe == FontPolicy(
        font_category_weights={
            "sans_serif": 40,
            "serif": 15,
            "monospace": 15,
            "handwriting": 0,
            "pixel": 0,
            "display": 0,
        },
        font_bold_probability=0.50,
        font_scale_range=(0.60, 0.80),
        font_distortion_probability=0.0,
        font_sx_range=(1.0, 1.0),
        font_sy_range=(1.0, 1.0),
        font_displacement_probability=0.0,
        font_dx_range=(0.0, 0.0),
        font_dy_range=(0.0, 0.0),
    )
    assert extended == FontPolicy() == FontPolicy(
        font_category_weights={
            "sans_serif": 40,
            "serif": 15,
            "monospace": 15,
            "handwriting": 5,
            "pixel": 20,
            "display": 5,
        },
        font_bold_probability=0.50,
        font_scale_range=(0.60, 0.80),
        font_distortion_probability=0.50,
        font_sx_range=(0.85, 1.15),
        font_sy_range=(0.90, 1.10),
        font_displacement_probability=0.50,
        font_dx_range=(-0.05, 0.05),
        font_dy_range=(-0.05, 0.05),
    )
    for policy, count in ((safe, 65), (extended, 101)):
        assert list(policy.font_category_weights) == ["sans_serif", "serif", "monospace", "handwriting", "pixel", "display"]
        assert sum(len(families) for category, groups in FONT_FAMILIES.items()
                   if policy.font_category_weights[category] for families in groups.values()) == count


@pytest.mark.parametrize("split,pool", [("train", "training"), ("val", "validation"), ("test", "test")])
def test_safe_production_sampling(split, pool):
    policy = FontPolicy.safe()
    categories = {family: category for category in FONT_FAMILIES
                  for family in faces_for(pool, category)}
    assert set(categories.values()) == set(FONT_FAMILIES)
    faces = {family: (False, True) for family in categories}
    rng = Random(42)
    counts = Counter()
    for _ in range(3000):
        draw = sample_font(rng, mode="mixed", split=split, faces=faces, policy=policy)
        assert set(draw) == {"font_family", "bold", "font_scale"}
        counts[categories[draw["font_family"]]] += 1
    assert counts["handwriting"] == counts["pixel"] == counts["display"] == 0
    for category, weight in policy.font_category_weights.items():
        assert counts[category] / 3000 == pytest.approx(weight / 70, abs=0.03)
