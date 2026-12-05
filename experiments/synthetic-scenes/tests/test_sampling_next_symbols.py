"""Symbol policies and renderer-compatible sampling."""
from collections import Counter
from random import Random

import pytest

from synthetic_scenes.sampling_next.appearance.flag import sample_flag
from synthetic_scenes.sampling_next.appearance.mine import sample_mine
from synthetic_scenes.sampling_next.constants.appearance import flag, mine
from synthetic_scenes.sampling_next.constants.appearance.style import BOARD_STYLE_WEIGHTS
from synthetic_scenes.sampling_next.policies.appearance.flag import FlagPolicy
from synthetic_scenes.sampling_next.policies.appearance.mine import MinePolicy
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style", BOARD_STYLE_WEIGHTS)
def test_default_and_native_delegation(style):
    rng = Random(1)
    state = rng.getstate()
    assert sample_flag(rng, style=style, mode="default", policy=FlagPolicy()) == {}
    assert rng.getstate() == state
    result = sample_mine(rng, style=style, mode="default", policy=MinePolicy(windows7_mine_variant_weights={"flower": 1}))
    assert result == ({"mine_variant": "flower"} if style == "windows7" else {})
    assert sample_flag(rng, style=style, mode="mixed", policy=FlagPolicy(independent_flag_probability=0)) == {}
    result = sample_mine(rng, style=style, mode="mixed", policy=MinePolicy(independent_mine_probability=0, windows7_mine_variant_weights={"flower": 1}))
    assert result == ({"mine_variant": "flower"} if style == "windows7" else {})


@pytest.mark.parametrize("design,base,base_weights", [("classic", "stepped", {"stepped": 1}), ("waving", "rounded", {"rounded": 1})])
def test_flag_independent_design_and_base(design, base, base_weights):
    options = {"flag_base_weights" if design == "classic" else "modern_flag_base_weights": base_weights}
    policy = FlagPolicy(independent_flag_probability=1, flag_design_weights={design: 1}, **options)
    result = sample_flag(Random(1), style="google", mode="mixed", policy=policy)
    assert result["flag_design"] == design and result["flag_base"] == base
    GameAppearance.model_validate({"style": "google", **result})


@pytest.mark.parametrize("symbol,sampler,policy_cls", [("flag", sample_flag, FlagPolicy), ("mine", sample_mine, MinePolicy)])
def test_transform_overrides_and_seeded_reproducibility(symbol, sampler, policy_cls):
    policy = policy_cls(**{f"independent_{symbol}_probability": 1, f"{symbol}_scale_range": [.8, .8],
                           f"{symbol}_flip_probability": 1, f"{symbol}_rotation_probability": 1,
                           f"{symbol}_rotation_range": [-10, -10], f"{symbol}_distortion_probability": 1,
                           f"{symbol}_sx_range": [.9, .9], f"{symbol}_sy_range": [1.1, 1.1],
                           f"{symbol}_displacement_probability": 1, f"{symbol}_dx_range": [.02, .02],
                           f"{symbol}_dy_range": [-.03, -.03]})
    def draw(seed):
        rng = Random(seed)
        return [sampler(rng, style="windows7", mode="mixed", policy=policy) for _ in range(50)]
    results = draw(11)
    assert results == draw(11)
    for result in results:
        assert result[f"{symbol}_scale"] == .8 and result[f"{symbol}_flip"] is True
        assert result[f"{symbol}_rotation"] == -10
        assert tuple(result[f"{symbol}_{key}"] for key in ("sx", "sy", "dx", "dy")) == (.9, 1.1, .02, -.03)
        assert "mine_variant" not in result
        GameAppearance.model_validate({"style": "windows7", **result})
    disabled = policy_cls(**{f"independent_{symbol}_probability": 1, f"{symbol}_flip_probability": 0,
                             f"{symbol}_rotation_probability": 0, f"{symbol}_distortion_probability": 0,
                             f"{symbol}_displacement_probability": 0})
    result = sampler(Random(2), style="classic", mode="mixed", policy=disabled)
    assert result[f"{symbol}_flip"] is False
    assert all(f"{symbol}_{key}" not in result for key in ("rotation", "sx", "sy", "dx", "dy"))


@pytest.mark.parametrize("symbol,sampler,policy_cls,weights", [
    ("flag", sample_flag, FlagPolicy, flag.FLAG_DESIGN_WEIGHTS),
    ("mine", sample_mine, MinePolicy, mine.MINE_DESIGN_WEIGHTS),
])
def test_design_distributions(symbol, sampler, policy_cls, weights):
    policy = policy_cls(**{f"independent_{symbol}_probability": 1})
    rng = Random(123)
    counts = Counter(sampler(rng, style="classic", mode="mixed", policy=policy)[f"{symbol}_design"] for _ in range(5000))
    for design, weight in weights.items():
        assert abs(counts[design] / 5000 - weight / sum(weights.values())) < .03


def test_windows7_variant_distribution():
    policy = MinePolicy(windows7_mine_variant_weights={"classic": 1, "flower": 3})
    rng = Random(8)
    draws = [sample_mine(rng, style="windows7", mode="default", policy=policy)["mine_variant"] for _ in range(3000)]
    assert .72 < draws.count("flower") / len(draws) < .78


@pytest.mark.parametrize("factory", [
    lambda: FlagPolicy(flag_design_weights={"unknown": 1}),
    lambda: FlagPolicy(flag_base_weights={"rounded": 1}),
    lambda: FlagPolicy(modern_flag_base_weights={"none": 0}),
    lambda: MinePolicy(windows7_mine_variant_weights={"circle": 1}),
    lambda: MinePolicy(mine_design_weights={"flower": -1}),
    lambda: FlagPolicy(independent_flag_probability=True),
    lambda: MinePolicy(mine_flip_probability=float("nan")),
    lambda: FlagPolicy(flag_scale_range=(0, 1)),
    lambda: MinePolicy(mine_sx_range=(-1, 1)),
    lambda: MinePolicy(mine_dy_range=(1, -1)),
    lambda: FlagPolicy(flag_rotation_range=(0, float("inf"))),
])
def test_invalid_policy(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize("sampler,policy", [(sample_flag, FlagPolicy()), (sample_mine, MinePolicy())])
def test_invalid_runtime_inputs(sampler, policy):
    with pytest.raises(ValueError):
        sampler(Random(1), style="unknown", mode="default", policy=policy)
    with pytest.raises(ValueError):
        sampler(Random(1), style="classic", mode="unknown", policy=policy)


@pytest.mark.parametrize("symbol,sampler,policy_cls,constants", [
    ("flag", sample_flag, FlagPolicy, flag), ("mine", sample_mine, MinePolicy, mine),
])
def test_transform_probabilities_and_default_ranges(symbol, sampler, policy_cls, constants):
    policy = policy_cls(**{f"independent_{symbol}_probability": 1})
    rng = Random(52)
    results = [sampler(rng, style="flat", mode="mixed", policy=policy) for _ in range(3000)]
    for suffix in ("rotation", "sx", "sy", "dx", "dy", "scale"):
        key = f"{symbol}_{suffix}"
        bounds = getattr(constants, key.upper() + "_RANGE")
        present = [result[key] for result in results if key in result]
        assert all(bounds[0] <= value <= bounds[1] for value in present)
        if suffix != "scale":
            assert .46 < len(present) / len(results) < .54
    assert .46 < sum(result[f"{symbol}_flip"] for result in results) / len(results) < .54
