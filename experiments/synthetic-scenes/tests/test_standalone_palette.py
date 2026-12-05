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
        generate_palette(seed=0, scopes=scopes, roles={"a": ColorRole("any", 2)}, constraints=[ColorDistance(within="a", min_distance=10)], budget=SearchBudget(candidate_pool_size=2, generation_attempts=100, search_steps=100, pool_retries=0))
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

    import numpy as np

    class OrderedGenerator:
        def permutation(self, values):
            return values.copy()

    rgb = np.array([(128, 128, 128), (0, 0, 0), (255, 255, 255)], dtype=np.uint8)
    lab, _, luminance = palette._vector.quantized_properties(rgb)
    monkeypatch.setattr(palette.np.random, "default_rng", lambda seed: OrderedGenerator())
    monkeypatch.setattr(
        palette,
        "_generate_pool",
        lambda scope, rng, budget, totals: palette._Pool(rgb, lab, luminance),
    )
    result = generate_palette(
        seed=0,
        scopes={"any": ColorScope()},
        roles={
            "first": ColorRole("any"),
            "second": ColorRole("any"),
        },
        constraints=[ColorDistance("first", "second", min_distance=0.7)],
        budget=SearchBudget(candidate_pool_size=3, generation_attempts=3, pool_retries=0),
    )
    assert result.diagnostics.backtracks > 0
    assert result.colors["first"] == ((0, 0, 0),)
    assert result.colors["second"] == ((255, 255, 255),)
    assert all(measurement.passed for measurement in result.measurements)


def test_vector_color_math_matches_scalar():
    import numpy as np

    from synthetic_scenes.color import _vector
    from synthetic_scenes.color.math import oklab_to_linear, relative_luminance

    lch = np.array([(0.6, 0.1, 35.0), (0.2, 0.0, 240.0), (0.9, 0.04, 350.0)])
    expected = [oklab_to_linear(oklch_to_oklab(sample)) for sample in lch]
    np.testing.assert_allclose(_vector.oklch_to_linear(lch), expected, atol=1e-12, rtol=0)
    rgb = np.array([(0, 0, 0), (128, 128, 128), (255, 0, 10)], dtype=np.uint8)
    lab, lch_out, luminance = _vector.quantized_properties(rgb)
    for index, value in enumerate(rgb):
        normalized = tuple(int(c) / 255 for c in value)
        assert lab[index] == pytest.approx(srgb_to_oklab(normalized), abs=1e-12)
        assert lch_out[index] == pytest.approx(oklab_to_oklch(srgb_to_oklab(normalized)), abs=1e-9)
        assert luminance[index] == pytest.approx(relative_luminance(normalized), abs=1e-12)


def test_vector_gamut_quantization_and_scope_boundaries():
    import numpy as np

    from synthetic_scenes.color import _vector

    linear = np.array([(0.0, 1.0, 0.0), (-1e-12, 0.0, 0.0), (1.0 + 1e-12, 0.0, 0.0)])
    assert _vector.linear_gamut_mask(linear).tolist() == [True, False, False]
    assert _vector.linear_to_quantized(linear[:1]).tolist() == [[0, 255, 0]]
    rgb = np.array([(128, 128, 128), (255, 0, 0), (0, 255, 0)], dtype=np.uint8)
    _, lch, _ = _vector.quantized_properties(rgb)
    scope = ColorScope(hue=(350, 30))
    assert _vector.scope_mask(scope, lch).tolist() == [scope_contains(scope, tuple(map(int, value))) for value in rgb]


def test_duplicate_samples_are_retained_and_distinct_indices_can_match(monkeypatch):
    from synthetic_scenes.color import palette

    import numpy as np

    class MidpointGenerator:
        def random(self, shape):
            return np.full(shape, 0.5)

        def permutation(self, values):
            return values.copy()

    monkeypatch.setattr(palette.np.random, "default_rng", lambda seed: MidpointGenerator())
    scope = ColorScope(lightness=(0.49, 0.51), chroma=(0.0, 0.0))
    result = generate_palette(
        seed=5,
        scopes={"gray": scope},
        roles={"pair": ColorRole("gray", count=2)},
        budget=SearchBudget(candidate_pool_size=2, generation_attempts=2, pool_retries=0, candidate_batch_size=1),
    )
    assert result.colors["pair"][0] == result.colors["pair"][1]
    assert result.diagnostics.generated == 2
    with pytest.raises(SearchExhausted):
        generate_palette(
            seed=5,
            scopes={"gray": scope},
            roles={"pair": ColorRole("gray", count=2)},
            constraints=[ColorDistance(within="pair", min_distance=0.01)],
            budget=SearchBudget(candidate_pool_size=2, generation_attempts=2, pool_retries=0),
        )
    with pytest.raises(SearchExhausted):
        generate_palette(
            seed=5,
            scopes={"gray": scope},
            roles={"pair": ColorRole("gray", count=2)},
            budget=SearchBudget(candidate_pool_size=1, generation_attempts=2, pool_retries=0),
        )


def test_candidate_batch_order_and_partial_generation_budget(monkeypatch):
    import numpy as np

    from synthetic_scenes.color import palette

    seen = []
    original = palette._vector.oklch_to_linear

    def record(lch):
        seen.append(lch.copy())
        return original(lch)

    monkeypatch.setattr(palette._vector, "oklch_to_linear", record)
    totals = {"generated": 0, "rejected_gamut": 0, "rejected_scope": 0}
    scope = ColorScope(lightness=(0.5, 0.5), chroma=(0.0, 0.0))
    pool = palette._generate_pool(scope, np.random.default_rng(1), SearchBudget(candidate_pool_size=5, generation_attempts=3, candidate_batch_size=2), totals)
    assert [len(batch) for batch in seen] == [2, 1]
    assert totals["generated"] == 3
    assert len(pool.rgb) <= 3
    seen.clear()
    other_totals = {"generated": 0, "rejected_gamut": 0, "rejected_scope": 0}
    other = palette._generate_pool(scope, np.random.default_rng(1), SearchBudget(candidate_pool_size=5, generation_attempts=3, candidate_batch_size=3), other_totals)
    assert np.array_equal(pool.rgb, other.rgb)
    assert totals == other_totals


def test_candidate_index_restored_after_backtracking(monkeypatch):
    import numpy as np
    from synthetic_scenes.color import palette

    class OrderedGenerator:
        def permutation(self, values):
            return values.copy()

    # The middle gray fails first; black and white must remain available afterward.
    rgb = np.array([(128, 128, 128), (0, 0, 0), (255, 255, 255)], dtype=np.uint8)
    lab, _, luminance = palette._vector.quantized_properties(rgb)
    monkeypatch.setattr(palette.np.random, "default_rng", lambda seed: OrderedGenerator())
    monkeypatch.setattr(palette, "_generate_pool", lambda *args: palette._Pool(rgb, lab, luminance))
    result = generate_palette(
        seed=0,
        scopes={"any": ColorScope()},
        roles={"first": ColorRole("any"), "second": ColorRole("any")},
        constraints=[ColorDistance("first", "second", min_distance=0.7)],
        budget=SearchBudget(candidate_pool_size=3, pool_retries=0),
    )
    assert result.diagnostics.backtracks > 0
    assert result.colors["first"] == ((0, 0, 0),)
    assert result.colors["second"] == ((255, 255, 255),)


def test_pool_shortage_retries_without_claiming_incompatibility():
    with pytest.raises(SearchExhausted) as error:
        generate_palette(
            seed=2,
            scopes={"any": ColorScope()},
            roles={"colors": ColorRole("any", count=3)},
            budget=SearchBudget(candidate_pool_size=2, generation_attempts=2, pool_retries=1),
        )
    assert error.value.diagnostics.pool_attempts == 2
    assert error.value.diagnostics.generated == 4


def test_batch_size_can_exceed_pool_size(monkeypatch):
    import numpy as np
    from synthetic_scenes.color import palette

    sizes = []
    convert = palette._vector.oklch_to_linear

    def record(lch):
        sizes.append(len(lch))
        return convert(lch)

    monkeypatch.setattr(palette._vector, "oklch_to_linear", record)
    totals = {"generated": 0, "rejected_gamut": 0, "rejected_scope": 0}
    palette._generate_pool(
        ColorScope(), np.random.default_rng(2),
        SearchBudget(candidate_pool_size=2, generation_attempts=5, candidate_batch_size=5),
        totals,
    )
    assert sizes == [5]
    assert totals["generated"] == 5


@pytest.mark.parametrize(
    ("hue_range", "expected_hues"),
    [
        ((0.0, 360.0), (0.0, 90.0, 270.0)),
        ((350.0, 30.0), (350.0, 0.0, 20.0)),
        ((90.0, 90.0), (90.0, 90.0, 90.0)),
        ((360.0, 0.0), (0.0, 0.0, 0.0)),
    ],
)
def test_bulk_candidate_sampling_scales_scopes(monkeypatch, hue_range, expected_hues):
    import numpy as np

    from synthetic_scenes.color import palette

    values = np.array([
        [0.0, 0.25, 0.0],
        [0.5, 0.5, 0.25],
        [0.75, 0.75, 0.75],
    ])
    observed = []

    class CandidateGenerator:
        def random(self, shape):
            assert shape == (3, 3)
            return values.copy()

    convert = palette._vector.oklch_to_linear

    def record(lch):
        observed.append(lch.copy())
        return convert(lch)

    monkeypatch.setattr(palette._vector, "oklch_to_linear", record)
    palette._generate_pool(
        ColorScope(lightness=(0.2, 0.6), chroma=(0.01, 0.05), hue=hue_range),
        CandidateGenerator(),
        SearchBudget(candidate_pool_size=3, generation_attempts=3, candidate_batch_size=3),
        {"generated": 0, "rejected_gamut": 0, "rejected_scope": 0},
    )
    assert observed[0][:, 0] == pytest.approx([0.2, 0.4, 0.5])
    assert observed[0][:, 1] == pytest.approx([0.02, 0.03, 0.04])
    assert observed[0][:, 2] == pytest.approx(expected_hues)


@pytest.mark.parametrize("seed", [0, -42, 1.25, "palette", b"palette", bytearray(b"palette")])
def test_supported_seed_types_are_reproducible(seed):
    options = {
        "seed": seed,
        "scopes": {"any": ColorScope()},
        "roles": {"color": ColorRole("any")},
        "budget": SearchBudget(candidate_pool_size=8, generation_attempts=64, pool_retries=0),
    }
    assert generate_palette(**options) == generate_palette(**options)


def test_one_numpy_generator_is_shared_between_scopes_and_batches(monkeypatch):
    import numpy as np

    from synthetic_scenes.color import palette

    actual_default_rng = np.random.default_rng
    created = []
    seen = []
    original = palette._generate_pool

    def create(seed):
        generator = actual_default_rng(seed)
        created.append(generator)
        return generator

    def record(scope, rng, budget, totals):
        seen.append(rng)
        return original(scope, rng, budget, totals)

    monkeypatch.setattr(palette.np.random, "default_rng", create)
    monkeypatch.setattr(palette, "_generate_pool", record)
    generate_palette(
        seed=42,
        scopes={"one": ColorScope(), "two": ColorScope()},
        roles={"a": ColorRole("one"), "b": ColorRole("two")},
        budget=SearchBudget(candidate_pool_size=2, generation_attempts=32, candidate_batch_size=2),
    )
    assert len(created) == 2
    assert created[0] is not created[1]
    assert seen == [created[0], created[0]]


def test_linear_lookup_matches_all_scalar_channel_values():
    import numpy as np

    from synthetic_scenes.color import _vector
    from synthetic_scenes.color.math import srgb_to_linear

    expected = np.array([srgb_to_linear((i / 255,))[0] for i in range(256)])
    np.testing.assert_array_equal(_vector._LINEAR_RGB_LUT, expected)
    assert _vector._LINEAR_RGB_LUT.dtype == np.float64
    with pytest.raises(ValueError):
        _vector._LINEAR_RGB_LUT.setflags(write=True)
    rgb = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    _, _, luminance = _vector.quantized_properties(rgb)
    np.testing.assert_allclose(luminance, expected, atol=2e-16, rtol=0)


@pytest.mark.parametrize("direction", ["unordered", "forward", "reverse"])
@pytest.mark.parametrize("ratio", [1.0, 1.5, 2.0, 21.0])
def test_contrast_filter_matches_ratios_at_boundaries(direction, ratio):
    import numpy as np

    from synthetic_scenes.color import palette

    assigned = 0.2
    lower = (assigned + 0.05) / ratio - 0.05
    upper = (assigned + 0.05) * ratio - 0.05
    values = np.array([
        0.0,
        assigned,
        1.0,
        *[np.nextafter(bound, step) for bound in (lower, upper) for step in (-np.inf, np.inf)],
        lower,
        upper,
    ])
    values = values[(values >= 0) & (values <= 1)]
    pool = palette._Pool(np.zeros((len(values), 3), dtype=np.uint8), np.zeros((len(values), 3)), values)
    candidate = palette._Candidate((0, 0, 0), (0.0, 0.0, 0.0), assigned)
    constraint = Contrast("a", "b", min_ratio=ratio) if direction == "unordered" else Contrast(lighter="a", darker="b", min_ratio=ratio)
    forward = direction != "reverse"
    selected = palette._filter_domain(constraint, candidate, pool, np.arange(len(values)), forward)
    expected = []
    for index, value in enumerate(values):
        other = palette._Candidate((0, 0, 0), (0.0, 0.0, 0.0), float(value))
        first, second = (candidate, other) if forward else (other, candidate)
        if palette._measure(constraint, first, second)[1]:
            expected.append(index)
    assert selected.tolist() == expected


@pytest.mark.parametrize("distance", [0.0, 0.05, 0.25, 1.0])
def test_distance_filter_matches_actual_distance(distance):
    import numpy as np

    from synthetic_scenes.color import palette

    positions = np.array([
        0.0,
        np.nextafter(distance, -np.inf),
        distance,
        np.nextafter(distance, np.inf),
        1.0,
    ])
    lab = np.column_stack((positions, np.zeros(len(positions)), np.zeros(len(positions))))
    pool = palette._Pool(np.zeros((len(positions), 3), dtype=np.uint8), lab, np.zeros(len(positions)))
    candidate = palette._Candidate((0, 0, 0), (0.0, 0.0, 0.0), 0.0)
    constraint = ColorDistance("a", "b", min_distance=distance)
    selected = palette._filter_domain(constraint, candidate, pool, np.arange(len(positions)), True)
    expected = np.flatnonzero(np.linalg.norm(lab - candidate.lab, axis=1) >= distance)
    assert selected.tolist() == expected.tolist()


def test_search_candidate_order_is_a_numpy_permutation(monkeypatch):
    import numpy as np

    from synthetic_scenes.color import palette

    calls = []
    actual_default_rng = np.random.default_rng
    generators = []

    class RecordingGenerator:
        def __init__(self, generator):
            self.generator = generator

        def permutation(self, values):
            result = self.generator.permutation(values)
            calls.append((values.copy(), result.copy()))
            return result

    def create(seed):
        generator = actual_default_rng(seed)
        generators.append(generator)
        return generator if len(generators) == 1 else RecordingGenerator(generator)

    monkeypatch.setattr(palette.np.random, "default_rng", create)
    generate_palette(
        seed=11,
        scopes={"any": ColorScope()},
        roles={"colors": ColorRole("any", count=3)},
        budget=SearchBudget(candidate_pool_size=8, generation_attempts=64, pool_retries=0),
    )
    assert calls
    assert all(sorted(before) == sorted(after) and len(after) == len(set(after)) for before, after in calls)
    assert len(calls[1][0]) == len(calls[0][0]) - 1


def test_standalone_default_search_budget():
    budget = SearchBudget()
    assert budget.candidate_pool_size == 256
    assert budget.candidate_batch_size == 512
    assert budget.generation_attempts == 4096
    assert budget.search_steps == 50000
    assert budget.pool_retries == 3
