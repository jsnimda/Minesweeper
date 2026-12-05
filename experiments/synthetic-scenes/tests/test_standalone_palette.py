import pytest

from synthetic_scenes.color.math import (
    contrast_ratio,
    in_srgb_gamut,
    oklab_to_srgb,
    oklab_to_oklch,
    oklch_to_oklab,
    quantize_rgb,
    srgb_to_oklab,
)
from synthetic_scenes.color.palette import (
    ColorDistance,
    ColorRole,
    ColorScope,
    Contrast,
    IncompatibleConstraints,
    InvalidConfiguration,
    SearchBudget,
    SearchExhausted,
    generate_palette,
    scope_contains,
    validate_palette,
)


def test_reference_conversions_and_contrast():
    assert srgb_to_oklab((1, 0, 0)) == pytest.approx((0.627955, 0.224863, 0.125846), abs=1e-5)
    assert contrast_ratio((0, 0, 0), (1, 1, 1)) == pytest.approx(21)
    assert contrast_ratio((0.5, 0.5, 0.5), (1, 1, 1)) == pytest.approx(3.97665, abs=1e-4)


def test_roundtrip_gamut_and_quantization():
    for rgb in ((0.1, 0.2, 0.3), (1, 0, 0), (0.4, 0.7, 0.8)):
        lab = srgb_to_oklab(rgb)
        assert oklab_to_srgb(lab) == pytest.approx(rgb, abs=2e-6)
        assert oklch_to_oklab(oklab_to_oklch(lab)) == pytest.approx(lab, abs=1e-7)
    assert not in_srgb_gamut((-0.01, 0, 1))
    assert quantize_rgb((0.5, 0, 1)) == (128, 0, 255)
    with pytest.raises(ValueError):
        quantize_rgb((1.01, 0, 0))


def test_scope_hue_wrap_and_achromatic():
    scope = ColorScope(hue=(350, 30))
    assert scope_contains(scope, (255, 0, 0))
    assert not scope_contains(scope, (0, 255, 0))
    assert scope_contains(scope, (128, 128, 128))
    assert not scope_contains(ColorScope(chroma=(0.1, 0.4)), (128, 128, 128))


def test_determinism_fixed_and_pairs():
    scopes = {"any": ColorScope()}
    roles = {"fixed": ColorRole("any", fixed=((0, 0, 0),)), "colors": ColorRole("any", count=3)}
    constraints = [Contrast(lighter="colors", darker="fixed", min_ratio=2), ColorDistance(within="colors", min_distance=0.05)]
    first = generate_palette(seed=42, scopes=scopes, roles=roles, constraints=constraints)
    second = generate_palette(seed=42, scopes=scopes, roles=roles, constraints=constraints)
    assert first == second
    assert first.colors["fixed"] == ((0, 0, 0),)
    assert len(first.measurements) == 6
    assert all(m.passed for m in validate_palette(first.colors, roles, scopes, constraints))


def test_cross_group_direction_and_final_quantized_validation():
    scopes = {"any": ColorScope()}
    roles = {"a": ColorRole("any", 2, ((255, 255, 255), (200, 200, 200))), "b": ColorRole("any", 2, ((0, 0, 0), (30, 30, 30)))}
    constraints = [Contrast(lighter="a", darker="b", min_ratio=2), ColorDistance("a", "b", 0.1)]
    result = generate_palette(seed=1, scopes=scopes, roles=roles, constraints=constraints)
    assert len(result.measurements) == 8
    assert all(m.passed for m in result.measurements)
    reversed_constraint = [Contrast(lighter="b", darker="a")]
    assert not all(m.passed for m in validate_palette(result.colors, roles, scopes, reversed_constraint))
    with pytest.raises(IncompatibleConstraints):
        generate_palette(seed=1, scopes=scopes, roles=roles, constraints=reversed_constraint)


def test_invalid_incompatible_and_exhausted():
    scopes = {"any": ColorScope()}
    roles = {"a": ColorRole("any")}
    with pytest.raises(InvalidConfiguration):
        generate_palette(seed=0, scopes=scopes, roles=roles, constraints=[Contrast("a", "missing")])
    with pytest.raises(IncompatibleConstraints):
        generate_palette(seed=0, scopes=scopes, roles=roles, constraints=[Contrast("a", "a", 2)])
    with pytest.raises(SearchExhausted) as error:
        generate_palette(seed=0, scopes=scopes, roles={"a": ColorRole("any", 2)}, constraints=[ColorDistance(within="a", min_distance=10)], budget=SearchBudget(pool_size=2, generation_attempts=100, search_steps=100, pool_retries=0))
    assert error.value.diagnostics.backtracks > 0
    assert error.value.diagnostics.pool_attempts == 1


def test_one_shot_constraints_are_enforced_and_measured():
    scopes = {"any": ColorScope()}
    roles = {
        "light": ColorRole("any", fixed=((255, 255, 255),)),
        "dark": ColorRole("any", fixed=((0, 0, 0),)),
    }
    constraint = Contrast(lighter="light", darker="dark", min_ratio=2)
    result = generate_palette(
        seed=0,
        scopes=scopes,
        roles=roles,
        constraints=iter([constraint]),
    )
    assert len(result.measurements) == 1
    assert result.measurements[0].passed
    measured = validate_palette(result.colors, roles, scopes, iter([constraint]))
    assert measured == result.measurements

    invalid = Contrast(lighter="dark", darker="light", min_ratio=2)
    with pytest.raises(IncompatibleConstraints):
        generate_palette(seed=0, scopes=scopes, roles=roles, constraints=iter([invalid]))
    assert not validate_palette(result.colors, roles, scopes, iter([invalid]))[0].passed


def test_validate_palette_rejects_invalid_configuration_and_extra_roles():
    scopes = {"any": ColorScope()}
    roles = {"ink": ColorRole("any")}
    colors = {"ink": ((0, 0, 0),)}
    with pytest.raises(InvalidConfiguration):
        validate_palette(colors, roles, scopes, iter([Contrast("ink", "missing")]))
    with pytest.raises(InvalidConfiguration):
        validate_palette(colors, {"ink": ColorRole("missing")}, scopes, ())
    with pytest.raises(InvalidConfiguration):
        validate_palette({**colors, "extra": ((255, 255, 255),)}, roles, scopes, ())


def test_backtracking_recovers_from_a_bad_first_candidate(monkeypatch):
    from synthetic_scenes.color import palette

    class OrderedRandom:
        def __init__(self, seed):
            pass

        def uniform(self, low, high):
            return low

        def shuffle(self, values):
            pass

    candidates = iter(((0.5, 0.5, 0.5), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)))
    monkeypatch.setattr(palette.random, "Random", OrderedRandom)
    monkeypatch.setattr(palette, "oklab_to_srgb", lambda lab: next(candidates))
    result = generate_palette(
        seed=0,
        scopes={"any": ColorScope()},
        roles={
            "first": ColorRole("any"),
            "second": ColorRole("any"),
        },
        constraints=[ColorDistance("first", "second", min_distance=0.7)],
        budget=SearchBudget(pool_size=3, generation_attempts=3, pool_retries=0),
    )
    assert result.diagnostics.backtracks > 0
    assert result.colors["first"] == ((0, 0, 0),)
    assert result.colors["second"] == ((255, 255, 255),)
    assert all(measurement.passed for measurement in result.measurements)
