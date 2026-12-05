from collections import Counter
from random import Random

import pytest

from synthetic_scenes.sampling_next.appearance.style import sample_style
from synthetic_scenes.sampling_next.appearance.surface import sample_surface
from synthetic_scenes.sampling_next.constants.appearance import style as style_policy
from synthetic_scenes.sampling_next.constants.appearance import surface as policy
from synthetic_scenes.schema import GameAppearance
from synthetic_scenes.sampling_next.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling_next.policies.appearance.surface import SurfacePolicy


STYLE_POLICY = StylePolicy()
SURFACE_POLICY = SurfacePolicy()

FIELDS = {
    "classic": {"classic_bevel_ratio", "classic_border_ratio", "classic_border_orientation"},
    "windows7": {"windows7_covered_shadow", "windows7_lighting_style"},
    "microsoft": {"microsoft_gap_ratio", "microsoft_elevation", "microsoft_elevation_ratio"},
    "google": {"google_boundary_mode", "boundary_ratio"},
    "flat": {"flat_border_ratio"},
    "rounded": {"rounded_gap_ratio", "rounded_radius_ratio"},
}
RANGES = {
    "classic_bevel_ratio": policy.CLASSIC_BEVEL_RATIO_RANGE,
    "classic_border_ratio": policy.CLASSIC_BORDER_RATIO_RANGE,
    "microsoft_gap_ratio": policy.MICROSOFT_GAP_RATIO_RANGE,
    "microsoft_elevation_ratio": policy.MICROSOFT_ELEVATION_RATIO_RANGE,
    "boundary_ratio": policy.GOOGLE_BOUNDARY_RATIO_RANGE,
    "flat_border_ratio": policy.FLAT_BORDER_RATIO_RANGE,
    "rounded_gap_ratio": policy.ROUNDED_GAP_RATIO_RANGE,
    "rounded_radius_ratio": policy.ROUNDED_RADIUS_RATIO_RANGE,
}


@pytest.mark.parametrize("style", FIELDS)
def test_surface_modes_and_schema(style):
    rng = Random(42)
    before = rng.getstate()
    assert sample_surface(rng, style=style, mode="default", policy=SURFACE_POLICY) == {}
    assert rng.getstate() == before
    seen = set()
    for _ in range(500):
        values = sample_surface(rng, style=style, mode="mixed", policy=SURFACE_POLICY)
        assert values.keys() <= FIELDS[style]
        assert "mine_variant" not in values
        assert "microsoft_elevation_ratio" not in values or values["microsoft_elevation"]
        for field in values.keys() & RANGES.keys():
            low, high = RANGES[field]
            assert low <= values[field] <= high
        GameAppearance.model_validate({"style": style, "theme": "blue" if style == "windows7" else "default", **values})
        seen.update(values)
    assert seen == FIELDS[style]


def test_style_distributions_and_independence():
    rng = Random(31415)
    samples = [sample_style(rng, policy=STYLE_POLICY) for _ in range(20000)]
    modes = Counter(item["mode"] for item in samples)
    styles = Counter(item["style"] for item in samples)
    assert abs(modes["default"] / len(samples) - .15) < .02
    for name, weight in style_policy.BOARD_STYLE_WEIGHTS.items():
        assert abs(styles[name] / len(samples) - weight / 100) < .02
        selected = [item for item in samples if item["style"] == name]
        assert abs(sum(item["mode"] == "default" for item in selected) / len(selected) - .15) < .03
        if name == "windows7":
            assert abs(sum(item["theme"] == "blue" for item in selected) / len(selected) - .5) < .03
            assert {item["theme"] for item in selected} == {"blue", "green"}
        else:
            assert all(item["theme"] == "default" for item in selected)


def test_surface_distributions():
    rng = Random(123)
    samples = {style: [sample_surface(rng, style=style, mode="mixed", policy=SURFACE_POLICY) for _ in range(10000)] for style in FIELDS}
    for style, fields in FIELDS.items():
        for field in fields & RANGES.keys() - {"microsoft_elevation_ratio"}:
            assert abs(sum(field in item for item in samples[style]) / 10000 - .5) < .025
    microsoft = samples["microsoft"]
    elevated = [item for item in microsoft if item["microsoft_elevation"]]
    assert abs(len(elevated) / 10000 - .5) < .025
    assert abs(sum("microsoft_elevation_ratio" in item for item in elevated) / len(elevated) - .5) < .03
    for style, field, weights in (
        ("classic", "classic_border_orientation", policy.CLASSIC_REVEALED_BORDER_WEIGHTS),
        ("windows7", "windows7_lighting_style", policy.WINDOWS7_LIGHTING_STYLE_WEIGHTS),
        ("google", "google_boundary_mode", policy.GOOGLE_BOUNDARY_MODE_WEIGHTS),
    ):
        counts = Counter(item[field] for item in samples[style])
        for value, weight in weights.items():
            assert abs(counts[value] / 10000 - weight / sum(weights.values())) < .025
    assert abs(sum(item["windows7_covered_shadow"] for item in samples["windows7"]) / 10000 - .5) < .025


def test_reproducibility_and_invalid_inputs():
    def draw(seed):
        rng = Random(seed)
        return [(selection := sample_style(rng, policy=STYLE_POLICY), sample_surface(rng, style=selection["style"], mode=selection["mode"], policy=SURFACE_POLICY)) for _ in range(100)]

    assert draw(9) == draw(9)
    assert draw(9) != draw(10)
    with pytest.raises(ValueError):
        sample_surface(Random(1), style="unknown", mode="default", policy=SURFACE_POLICY)
    with pytest.raises(ValueError):
        sample_surface(Random(1), style="classic", mode="unknown", policy=SURFACE_POLICY)
