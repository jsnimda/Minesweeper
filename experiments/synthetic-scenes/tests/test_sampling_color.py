from copy import deepcopy
from random import Random
from types import SimpleNamespace

import pytest

from synthetic_scenes.color.math import contrast_ratio, relative_luminance
from synthetic_scenes.color.palette import (
    ColorDistance,
    Contrast,
    Diagnostics,
    SearchBudget,
    SearchExhausted,
    scope_contains,
)
from synthetic_scenes.sampling.appearance import color
from synthetic_scenes.sampling.constants.appearance import color as defaults
from synthetic_scenes.sampling.policies.appearance.color import ColorPolicy


@pytest.mark.parametrize("mode", ["light", "dark"])
@pytest.mark.parametrize("colorfulness", ["neutral", "subtle", "colorful", "vibrant"])
def test_complete_palette_constraints_and_scopes(mode, colorfulness):
    result = color.sample_color_palette(policy=ColorPolicy(),
        rng=Random(42),
        style="windows7",
        mode=mode,
        colorfulness=colorfulness,
    )
    assert result.style == "windows7"
    assert result.mode == mode
    assert result.colorfulness == colorfulness
    assert set(result.colors) == {
        "background",
        "covered",
        "revealed",
        "digit",
        "flag_fill",
        "flag_ink",
        "mine_body",
        "question_mark",
        "exploded_fill",
        "wrong_flag_cross",
    }
    assert len(result.colors["digit"]) == 8
    assert sum(map(len, result.colors.values())) == 17
    assert all(measurement.passed for measurement in result.measurements)
    assert len(result.measurements) == 18
    cross_measurements = {
        measurement.second[0]: measurement
        for measurement in result.measurements
        if measurement.first[0] == "wrong_flag_cross"
    }
    assert set(cross_measurements) == {"revealed", "mine_body"}
    assert all(
        measurement.passed and measurement.value >= defaults.MIN_FOREGROUND_CONTRAST
        for measurement in cross_measurements.values()
    )
    scopes = color.build_color_scopes(mode=mode, colorfulness=colorfulness, policy=ColorPolicy())
    for role, colors in result.colors.items():
        scope = scopes["surface" if role in ("background", "covered", "revealed") else "foreground"]
        assert all(scope_contains(scope, rgb) for rgb in colors)
    covered = relative_luminance(tuple(c / 255 for c in result.colors["covered"][0]))
    revealed = relative_luminance(tuple(c / 255 for c in result.colors["revealed"][0]))
    assert (revealed > covered) if mode == "light" else (covered > revealed)
    surfaces = {
        role: tuple(c / 255 for c in result.colors[role][0])
        for role in ("background", "covered", "revealed")
    }
    assert contrast_ratio(surfaces["background"], surfaces["covered"]) >= defaults.MIN_BACKGROUND_SURFACE_CONTRAST
    assert contrast_ratio(surfaces["background"], surfaces["revealed"]) >= defaults.MIN_BACKGROUND_REVEALED_CONTRAST
    assert contrast_ratio(surfaces["covered"], surfaces["revealed"]) >= defaults.MIN_SURFACE_CONTRAST
    with pytest.raises(TypeError):
        result.colors["digit"] = ()


def test_deterministic_sampling_and_preserved_defaults():
    original_distribution = deepcopy(defaults.SURFACE_COLORFULNESS_DISTRIBUTION)
    original_ranges = deepcopy(defaults.SURFACE_LIGHTNESS_RANGES)
    first = color.sample_color_palette(policy=ColorPolicy(), rng=Random(7), style="flat", mode="light")
    second = color.sample_color_palette(policy=ColorPolicy(), rng=Random(7), style="flat", mode="light")
    assert first == second
    assert defaults.SURFACE_COLORFULNESS_DISTRIBUTION == original_distribution
    assert defaults.SURFACE_LIGHTNESS_RANGES == original_ranges


def test_overrides_and_single_generator_call(monkeypatch):
    calls = []
    diagnostics = Diagnostics(1, 0, 0, 0, 0, 0)

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(colors={}, measurements=(), diagnostics=diagnostics)

    monkeypatch.setattr(color, "generate_palette", fake_generate)
    budget = SearchBudget(candidate_pool_size=5)
    custom_distribution = {
        "custom": {
            "weight": 1,
            "max_chroma": {
                "light": 0.03,
                "dark": 0.04,
            },
        },
    }
    rng = Random(17)
    expected_seed = Random(17).getrandbits(64)
    result = color.sample_color_palette(
        rng=rng,
        style="windows7",
        mode="dark",
        colorfulness="custom",
        policy=ColorPolicy(
            budget=budget,
            surface_colorfulness_distribution=custom_distribution,
            surface_lightness_ranges={"light": (0.55, 1.0), "dark": (0.1, 0.4)},
            foreground_lightness_range=(0.2, 0.9),
            foreground_chroma_range=(0.01, 0.2),
            hue_range=(10.0, 200.0),
            min_background_surface_contrast=1.1,
            min_surface_contrast=1.2,
            min_foreground_contrast=1.3,
            min_background_revealed_contrast=1.4,
            min_digit_distance=0.05,
        ),
    )
    assert len(calls) == 1
    call = calls[0]
    assert call["seed"] == expected_seed
    assert call["budget"] is budget
    assert call["scopes"]["surface"].lightness == (0.1, 0.4)
    assert call["scopes"]["surface"].chroma == (0.0, 0.04)
    assert call["scopes"]["foreground"].lightness == (0.2, 0.9)
    assert call["scopes"]["foreground"].chroma == (0.01, 0.2)
    assert call["scopes"]["foreground"].hue == (10.0, 200.0)
    assert call["constraints"][0].min_ratio == 1.1
    assert call["constraints"][1].min_ratio == 1.2
    assert call["constraints"][2].min_ratio == 1.3
    cross_constraints = {
        constraint.second: constraint.min_ratio
        for constraint in call["constraints"]
        if getattr(constraint, "first", None) == "wrong_flag_cross"
    }
    assert cross_constraints == {"revealed": 1.3, "mine_body": 1.3}
    assert len(call["constraints"]) == 12
    assert call["constraints"][-2].min_ratio == 1.4
    assert call["constraints"][-1] == ColorDistance(within="digit", min_distance=0.05)
    assert (result.style, result.mode, result.colorfulness) == ("windows7", "dark", "custom")


def test_policy_selection_and_failure_propagation(monkeypatch):
    failure = SearchExhausted("exhausted", Diagnostics(1, 1, 0, 0, 0, 0))
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise failure

    monkeypatch.setattr(color, "generate_palette", fail)
    distribution = {
        "off": {"weight": 0, "max_chroma": {"light": 0.01, "dark": 0.01}},
        "chosen": {"weight": 3, "max_chroma": {"light": 0.07, "dark": 0.07}},
    }
    with pytest.raises(SearchExhausted) as caught:
        color.sample_color_palette(
            rng=Random(3),
            style="google",
            mode="light",
            policy=ColorPolicy(surface_colorfulness_distribution=distribution),
        )
    assert caught.value is failure
    assert len(calls) == 1
    assert calls[0]["scopes"]["surface"].chroma == (0.0, 0.07)


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])
def test_style_validation_and_default_parameters(style, monkeypatch):
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(colors={"covered": ((0, 0, 0),)}, measurements=(), diagnostics=Diagnostics(1, 0, 0, 0, 0, 0))

    monkeypatch.setattr(color, "generate_palette", fake_generate)
    result = color.sample_color_palette(policy=ColorPolicy(),
        rng=Random(0),
        style=style,
        mode="light",
        colorfulness="subtle",
    )
    assert result.style == style
    assert calls[0]["scopes"]["surface"].lightness == defaults.SURFACE_LIGHTNESS_RANGES["light"]
    assert calls[0]["scopes"]["surface"].relative_chroma == (0.10, 0.35)
    assert calls[0]["scopes"]["surface"].gamut_aware
    assert calls[0]["scopes"]["foreground"].gamut_aware
    assert calls[0]["scopes"]["foreground"].chroma == defaults.FOREGROUND_CHROMA_RANGE
    if style == "classic":
        assert set(calls[0]["roles"]) & {"background", "covered", "revealed"} == {"covered"}
        assert len(calls[0]["constraints"]) == 8
        assert all(c.min_ratio == defaults.MIN_FOREGROUND_CONTRAST for c in calls[0]["constraints"])
    else:
        assert len(calls[0]["constraints"]) == 11
        assert calls[0]["constraints"][0].min_ratio == defaults.MIN_BACKGROUND_SURFACE_CONTRAST
        assert calls[0]["constraints"][1].min_ratio == defaults.MIN_SURFACE_CONTRAST
        assert calls[0]["constraints"][2].min_ratio == defaults.MIN_FOREGROUND_CONTRAST
    assert not any(isinstance(c, ColorDistance) for c in calls[0]["constraints"])


@pytest.mark.parametrize("mode", ["light", "dark"])
def test_surface_constraints_and_optional_background_revealed(mode):
    policy = ColorPolicy()
    assert policy.min_background_revealed_contrast == defaults.MIN_BACKGROUND_REVEALED_CONTRAST
    assert policy.min_digit_distance is None
    constraints = color.build_color_constraints(mode=mode, policy=policy)
    assert constraints[0] == Contrast("background", "covered", min_ratio=defaults.MIN_BACKGROUND_SURFACE_CONTRAST)
    assert constraints[1] == Contrast(
        lighter="revealed" if mode == "light" else "covered",
        darker="covered" if mode == "light" else "revealed",
        min_ratio=defaults.MIN_SURFACE_CONTRAST,
    )
    assert constraints[-1] == Contrast("background", "revealed", min_ratio=defaults.MIN_BACKGROUND_REVEALED_CONTRAST)
    assert color.build_color_constraints(mode=mode, policy=ColorPolicy(min_background_revealed_contrast=None)) == constraints[:-1]
    custom = color.build_color_constraints(mode=mode, policy=ColorPolicy(min_background_revealed_contrast=2.0))
    assert custom[:-1] == constraints[:-1]
    assert custom[-1] == Contrast("background", "revealed", min_ratio=2.0)


def test_invalid_options_are_rejected():
    with pytest.raises(ValueError):
        color.sample_color_palette(policy=ColorPolicy(), rng=Random(0), style="unknown", mode="light")
    with pytest.raises(ValueError):
        color.sample_color_palette(policy=ColorPolicy(), rng=Random(0), style="classic", mode="unknown")
    with pytest.raises(ValueError):
        color.sample_color_palette(policy=ColorPolicy(), rng=Random(0), style="classic", mode="light", colorfulness="unknown")
    with pytest.raises(ValueError):
        ColorPolicy(surface_colorfulness_distribution={})


def test_mixed_default_search_budget(monkeypatch):
    calls = []

    def fake_generate(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(colors={"covered": ((0, 0, 0),)}, measurements=(), diagnostics=Diagnostics(1, 0, 0, 0, 0, 0))

    monkeypatch.setattr(color, "generate_palette", fake_generate)
    color.sample_color_palette(policy=ColorPolicy(), rng=Random(0), style="classic", mode="light", colorfulness="neutral")
    assert calls[0]["budget"] == SearchBudget(
        candidate_pool_size=64,
        candidate_batch_size=96,
        generation_attempts=4096,
        search_steps=500,
        pool_retries=3,
    )


@pytest.mark.parametrize('mode', ['light', 'dark'])
@pytest.mark.parametrize('colorfulness', ['neutral', 'subtle', 'colorful', 'vibrant'])
def test_classic_shared_surface_and_foreground_constraints(mode, colorfulness):
    policy = ColorPolicy()
    def sample():
        return color.sample_color_palette(rng=Random(42), style='classic', mode=mode,
                                          colorfulness=colorfulness, policy=policy)
    result = sample()
    assert result == sample()
    assert result.colors['background'] == result.colors['covered'] == result.colors['revealed']
    assert len(result.measurements) == 15
    assert all(m.passed for m in result.measurements)
    for measurement in result.measurements:
        a = result.colors[measurement.first[0]][measurement.first[1]]
        b = result.colors[measurement.second[0]][measurement.second[1]]
        assert measurement.value == pytest.approx(contrast_ratio(tuple(v / 255 for v in a), tuple(v / 255 for v in b)))
        assert measurement.value >= policy.min_foreground_contrast
    scopes = color.build_color_scopes(mode=mode, colorfulness=colorfulness, policy=policy)
    assert scope_contains(scopes['surface'], result.colors['covered'][0])


def test_named_appearance_mode_weights():
    from synthetic_scenes.sampling.constants.appearance import style

    assert style.SAFE_APPEARANCE_MODE_WEIGHTS == {"default": 50, "mixed": 50}
    assert style.EXTENDED_APPEARANCE_MODE_WEIGHTS == {"default": 15, "mixed": 85}
    assert style.APPEARANCE_MODE_WEIGHTS == style.EXTENDED_APPEARANCE_MODE_WEIGHTS
    for weights in (style.SAFE_APPEARANCE_MODE_WEIGHTS, style.EXTENDED_APPEARANCE_MODE_WEIGHTS):
        assert sum(weights.values()) == 100


def test_shared_and_active_colorfulness():
    ranges = {
        "neutral": (0, 0.10),
        "subtle": (0.10, 0.35),
        "colorful": (0.35, 0.70),
        "vibrant": (0.70, 0.95),
    }
    shared = defaults.SHARED_SURFACE_COLORFULNESS_DISTRIBUTION
    assert shared == {name: {"weight": 25, "relative_chroma": bounds} for name, bounds in ranges.items()}
    assert sum(item["weight"] for item in shared.values()) == 100
    active = ColorPolicy().surface_colorfulness_distribution
    assert [item["weight"] for item in active.values()] == [25, 35, 30, 10]
    assert {name: item["relative_chroma"] for name, item in active.items()} == ranges


def test_semantic_foreground_ranges():
    full = (0, 1)
    hue = (0, 360)
    assert defaults.EXTENDED_FOREGROUND_RANGES == (full, (0, 0.25), hue)
    assert defaults.SAFE_FOREGROUND_RANGES == {
        "digit": defaults.EXTENDED_FOREGROUND_RANGES,
        "flag_fill": ((0.35, 0.75), (0.12, 0.25), (350, 45)),
        "flag_ink": (full, (0, 0.04), hue),
        "mine_body": (full, (0, 0.04), hue),
        "question_mark": (full, (0, 0.15), hue),
        "exploded_fill": ((0.45, 0.85), (0.12, 0.25), (350, 75)),
        "wrong_flag_cross": ((0.35, 0.80), (0.12, 0.25), (350, 40)),
        "starting_marker": (full, (0, 0.15), hue),
    }
    for lightness, chroma, angles in defaults.SAFE_FOREGROUND_RANGES.values():
        ColorPolicy(foreground_lightness_range=lightness, foreground_chroma_range=chroma, hue_range=angles)
        assert angles == hue or angles[0] > angles[1]


def test_named_foreground_contrast():
    assert defaults.SAFE_MIN_FOREGROUND_CONTRAST == 3
    assert defaults.SAFE_CHALLENGING_FOREGROUND_MIN_CONTRAST is None
    assert defaults.EXTENDED_MIN_FOREGROUND_CONTRAST == defaults.MIN_FOREGROUND_CONTRAST == 2
    assert defaults.EXTENDED_CHALLENGING_FOREGROUND_MIN_CONTRAST == defaults.CHALLENGING_FOREGROUND_MIN_CONTRAST == 1.5


@pytest.mark.parametrize("factory", [ColorPolicy.safe, ColorPolicy.extended])
def test_named_sampling(factory, monkeypatch):
    policy = factory()
    assert policy.surface_colorfulness_distribution == defaults.SHARED_SURFACE_COLORFULNESS_DISTRIBUTION
    assert policy.min_foreground_contrast == (3 if factory == ColorPolicy.safe else 2)
    assert policy.challenging_foreground_min_contrast == (None if factory == ColorPolicy.safe else 1.5)
    calls = []

    def capture(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(colors={}, measurements=(), diagnostics=None)

    monkeypatch.setattr(color, "generate_palette", capture)
    rng = Random(42)
    for index, name in enumerate(defaults.SHARED_SURFACE_COLORFULNESS_DISTRIBUTION):
        for draw in (index * 25, index * 25 + 24):
            monkeypatch.setattr(rng, "randrange", lambda total: draw)
            result = color.sample_color_palette(rng=rng, style="flat", mode="light", policy=policy)
            assert result.colorfulness == name
    roles, scopes = calls[0]["roles"], calls[0]["scopes"]
    assert "starting_marker" not in roles and "starting_marker" not in scopes
    for role, bounds in defaults.SAFE_FOREGROUND_RANGES.items():
        if role == "starting_marker":
            continue
        scope = scopes[roles[role].scope]
        expected = bounds if factory == ColorPolicy.safe else defaults.EXTENDED_FOREGROUND_RANGES
        assert (scope.lightness, scope.chroma, scope.hue) == expected


@pytest.mark.parametrize("factory,attempts", [(ColorPolicy.safe, 1), (ColorPolicy.extended, 2)])
def test_named_exhaustion(factory, attempts, monkeypatch):
    calls = []

    def fail(**kwargs):
        calls.append(kwargs)
        raise SearchExhausted("exhausted", Diagnostics(4, 0, 0, 0, 0, 0))

    monkeypatch.setattr(color, "generate_palette", fail)
    with pytest.raises(SearchExhausted):
        color.sample_color_palette(rng=Random(42), style="flat", mode="light", policy=factory())
    assert len(calls) == attempts
    if attempts == 2:
        first, second = calls
        assert first["seed"] == second["seed"]
        for before, after in zip(first["constraints"], second["constraints"]):
            if before.first in defaults.SAFE_FOREGROUND_RANGES:
                assert before.min_ratio == 2 and after.min_ratio == 1.5
            else:
                assert before == after


def test_extended_successful_relaxation(monkeypatch):
    policy = ColorPolicy.extended()
    options = dict(style="flat", mode="light", policy=policy, instrumentation=True)
    assert not color.sample_color_palette(rng=Random(42), **options).relaxed

    generate = color.generate_palette
    calls = []
    successful = []

    def exhaust_once(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            raise SearchExhausted("exhausted", Diagnostics(1, 256, 0, 0, 500, 500))
        successful.append(generate(**kwargs))
        return successful[-1]

    monkeypatch.setattr(color, "generate_palette", exhaust_once)
    result = color.sample_color_palette(rng=Random(42), **options)
    first, retry = calls
    assert first["seed"] == retry["seed"]
    assert first["instrumentation"] and retry["instrumentation"]
    assert len(first["constraints"]) == len(retry["constraints"])
    for before, after in zip(first["constraints"], retry["constraints"]):
        if isinstance(before, Contrast) and before.first in defaults.SAFE_FOREGROUND_RANGES:
            assert before.min_ratio == 2
            assert after == color.replace(before, min_ratio=1.5)
        else:
            assert after == before
    assert result.relaxed
    assert result.colors == successful[0].colors
    assert result.measurements == successful[0].measurements
    assert all(m.passed for m in result.measurements)
    assert result.diagnostics == successful[0].diagnostics


def test_safe_wrapped_hues_and_contrast():
    policy = ColorPolicy.safe()
    result = color.sample_color_palette(rng=Random(42), style="flat", mode="dark", policy=policy)
    scopes = color.build_color_scopes(mode="dark", colorfulness=result.colorfulness, policy=policy)
    for role, scope in scopes.items():
        if role in result.colors:
            assert all(scope_contains(scope, rgb) for rgb in result.colors[role])
    assert not result.relaxed
    assert all(m.value >= 3 for m in result.measurements if m.first[0] in policy.foreground_ranges)


@pytest.mark.parametrize("kwargs", [
    {"foreground_ranges": {"unknown": defaults.EXTENDED_FOREGROUND_RANGES}},
    {"foreground_ranges": {"flag_fill": ((0, 1), (0, 1), (361, 45))}},
    {"challenging_foreground_min_contrast": 3},
    {"challenging_foreground_min_contrast": False},
])
def test_invalid_semantic_policy(kwargs):
    with pytest.raises(ValueError):
        ColorPolicy(**kwargs)
