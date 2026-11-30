"""Checks for the shared primary surface color policy."""

from random import Random

import pytest

from synthetic_scenes.minesweeper.color_sampling import (
    COLOR_MODE_WEIGHTS, COLOR_THEME_WEIGHTS, DARK_COVERED_LUMINANCE_RANGE,
    CLASSIC_HIGHLIGHT_MIX_RANGE, CLASSIC_SHADOW_MIX_RANGE, CLASSIC_REVEALED_EDGE_MIX_RANGE,
    WINDOWS7_LIGHTING_MULTIPLIER_RANGE, WINDOWS7_COVERED_EDGE_MIX_RANGE, WINDOWS7_REVEALED_EDGE_MIX_RANGE,
    MICROSOFT_GRADIENT_MULTIPLIER_RANGE, MICROSOFT_COVERED_EDGE_MIX_RANGE,
    MICROSOFT_REVEALED_EDGE_MIX_RANGE, MICROSOFT_GAP_MIX_RANGE,
    MICROSOFT_FLAG_SURFACE_TINT_PROBABILITY, MICROSOFT_FLAG_SURFACE_MIX_RANGE,
    FLAT_EDGE_MIX_RANGE, ROUNDED_GAP_MIX_RANGE, ROUNDED_GAP_DIRECTION_WEIGHTS,
    GOOGLE_BOUNDARY_MIX_RANGE, GOOGLE_CHECKERBOARD_MIX_RANGE,
    DARK_MIN_LUMINANCE_GAP, DARK_REVEALED_LUMINANCE_RANGE,
    LIGHT_COVERED_LUMINANCE_RANGE, LIGHT_MIN_LUMINANCE_GAP,
    LIGHT_REVEALED_LUMINANCE_RANGE, PREDEFINED_SURFACE_PALETTES,
    SURFACE_SATURATION_RANGES, _valid_surface_palette, color_at_luminance,
    contrast_ratio, derive_classic_colors, derive_windows7_colors, derive_microsoft_colors,
    derive_flat_edges, derive_rounded_gap,
    derive_google_checkerboard,
    derive_google_boundary, generate_surface_palette,
    linearize_srgb, mix_rgb, relative_luminance, sample_auxiliary_colors,
    sample_predefined_palette, sample_surface_palette,
)
from synthetic_scenes.minesweeper.palette import BoardPalette


def test_color_math():
    assert linearize_srgb(0.04045) == pytest.approx(0.04045 / 12.92)
    assert relative_luminance('#000000') == 0
    assert relative_luminance('#ffffff') == pytest.approx(1)
    assert relative_luminance('#ff0000') == pytest.approx(0.2126)
    assert relative_luminance('#808080') == pytest.approx(0.21586, abs=0.00001)
    assert contrast_ratio('#000000', '#ffffff') == pytest.approx(21)
    assert contrast_ratio('#ffffff', '#000000') == pytest.approx(21)
    assert contrast_ratio('#123456', '#123456') == pytest.approx(1)
    with pytest.raises(ValueError):
        relative_luminance('#xx0000')


@pytest.mark.parametrize('hue,saturation,target', [
    (0, 0, 0), (0.15, 0.8, 0.12), (0.5, 0.45, 0.5), (0.8, 0.8, 0.9), (1, 1, 1),
])
def test_target_luminance(hue, saturation, target):
    color = color_at_luminance(hue, saturation, target)
    assert relative_luminance(color) == pytest.approx(target, abs=0.005)


def test_predefined_inventory():
    assert {name: len(pairs) for name, pairs in PREDEFINED_SURFACE_PALETTES.items()} == {
        'neutral': 6, 'muted': 6, 'pastel': 4, 'vibrant': 4, 'warm': 6, 'dark': 4,
    }
    pairs = [pair for group in PREDEFINED_SURFACE_PALETTES.values() for pair in group]
    assert len(set(pairs)) == 30
    for category, group in PREDEFINED_SURFACE_PALETTES.items():
        for covered, revealed in group:
            assert _valid_surface_palette(BoardPalette(covered=covered, revealed=revealed),
                                          'dark' if category == 'dark' or (category == 'warm' and covered == '#77604b') else 'light')


@pytest.mark.parametrize('sampler', [sample_predefined_palette, generate_surface_palette, sample_surface_palette])
def test_seeded_sampling_and_primary_roles(sampler):
    first_rng, second_rng = Random(42), Random(42)
    first = [sampler(first_rng) for _ in range(20)]
    assert first == [sampler(second_rng) for _ in range(20)]
    for palette in first:
        if palette is None:
            assert sampler is sample_surface_palette
            continue
        assert isinstance(palette, BoardPalette)
        assert set(palette.model_dump(exclude_none=True)) == {'covered', 'revealed'}
        assert palette.covered != palette.revealed
        for style in ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'):
            palette.validate_style(style)


@pytest.mark.parametrize('theme', COLOR_THEME_WEIGHTS)
@pytest.mark.parametrize('category', SURFACE_SATURATION_RANGES)
def test_generated_quantized_constraints(theme, category):
    rng = Random(1234)
    if theme == 'light':
        covered_range, revealed_range, gap = (LIGHT_COVERED_LUMINANCE_RANGE,
                                               LIGHT_REVEALED_LUMINANCE_RANGE, LIGHT_MIN_LUMINANCE_GAP)
    else:
        covered_range, revealed_range, gap = (DARK_COVERED_LUMINANCE_RANGE,
                                               DARK_REVEALED_LUMINANCE_RANGE, DARK_MIN_LUMINANCE_GAP)
    for _ in range(100):
        palette = generate_surface_palette(rng, theme=theme, saturation_category=category)
        covered = relative_luminance(palette.covered)
        revealed = relative_luminance(palette.revealed)
        assert covered_range[0] <= covered <= covered_range[1]
        assert revealed_range[0] <= revealed <= revealed_range[1]
        assert (revealed - covered if theme == 'light' else covered - revealed) >= gap
        assert palette.covered != palette.revealed


def test_modes_and_invalid_selections():
    assert COLOR_MODE_WEIGHTS == {'default': 0.2, 'predefined': 0.4, 'generated': 0.4}
    with pytest.raises(ValueError):
        generate_surface_palette(Random(1), theme='unknown')
    with pytest.raises(ValueError):
        generate_surface_palette(Random(1), saturation_category='unknown')


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_sampling_does_not_change_default_renderer(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    baseline, baseline_metadata = render_board(game, style=style)
    sample_surface_palette(Random(42))
    after, after_metadata = render_board(game, style=style)
    assert baseline.tobytes() == after.tobytes()
    assert baseline_metadata == after_metadata
    assert 'palette_override' not in after_metadata['style_parameters']


class ModeRandom(Random):
    """Select a mode explicitly while retaining seeded draws within that mode."""

    def __init__(self, mode):
        super().__init__(42)
        self.mode = mode

    def choices(self, population, weights=None, *, cum_weights=None, k=1):
        if tuple(population) == tuple(COLOR_MODE_WEIGHTS):
            return [self.mode]
        return super().choices(population, weights=weights, cum_weights=cum_weights, k=k)


@pytest.mark.parametrize('mode', ['default', 'predefined', 'generated'])
def test_each_sampling_mode_is_deterministic(mode):
    first = sample_surface_palette(ModeRandom(mode))
    assert first == sample_surface_palette(ModeRandom(mode))
    if mode == 'default':
        assert first is None
    else:
        assert isinstance(first, BoardPalette)
        if mode == 'predefined':
            assert (first.covered, first.revealed) in {
                pair for group in PREDEFINED_SURFACE_PALETTES.values() for pair in group
            }
        else:
            assert any(_valid_surface_palette(first, theme) for theme in COLOR_THEME_WEIGHTS)


def test_default_does_not_validate_primary_luminance(monkeypatch):
    def unexpected_validation(*args):
        raise AssertionError('default mode must not validate generated colors')

    monkeypatch.setattr(
        'synthetic_scenes.minesweeper.color_sampling._valid_surface_palette', unexpected_validation,
    )
    assert sample_surface_palette(ModeRandom('default')) is None


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_default_mode_preserves_every_builtin_theme(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import STYLES, render_board
    import numpy as np

    game = generate_game(rows=2, columns=4, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY, CellState.HIDDEN]])
    for theme in STYLES[style].THEMES:
        baseline, baseline_metadata = render_board(game, style=style, theme=theme, visible_cells=cells)
        override = sample_surface_palette(ModeRandom('default'))
        actual, actual_metadata = render_board(
            game, style=style, theme=theme, visible_cells=cells, palette_override=override,
        )
        assert actual.tobytes() == baseline.tobytes()
        assert actual_metadata == baseline_metadata
        assert 'palette_override' not in actual_metadata['style_parameters']


def test_seeded_sampling_mode_sequence_is_reproducible():
    class RecordingRandom(Random):
        def __init__(self, seed):
            super().__init__(seed)
            self.modes = []

        def choices(self, population, weights=None, *, cum_weights=None, k=1):
            result = super().choices(population, weights=weights, cum_weights=cum_weights, k=k)
            if tuple(population) == tuple(COLOR_MODE_WEIGHTS):
                self.modes.append(result[0])
            return result

    first_rng, second_rng = RecordingRandom(987), RecordingRandom(987)
    first = [sample_surface_palette(first_rng) for _ in range(30)]
    second = [sample_surface_palette(second_rng) for _ in range(30)]
    assert first == second
    assert first_rng.modes == second_rng.modes
    assert set(first_rng.modes) == set(COLOR_MODE_WEIGHTS)
    assert all((palette is None) == (mode == 'default')
               for mode, palette in zip(first_rng.modes, first))


def test_rgb_mixing_and_endpoints():
    assert mix_rgb('#123456', '#abcdef', 0) == '#123456'
    assert mix_rgb('#123456', '#abcdef', 1) == '#abcdef'
    assert mix_rgb('#000000', '#ffffff', 0.5) == '#808080'
    assert mix_rgb('#010203', '#000000', 0.5) == '#000102'
    with pytest.raises(ValueError):
        mix_rgb('#000000', '#ffffff', 1.1)
    with pytest.raises(ValueError):
        mix_rgb('#bad', '#ffffff', 0.5)


def test_auxiliary_derivations_use_relative_luminance_and_preserve_roles():
    # Green has a lower RGB sum but greater luminance than blue.
    palette = BoardPalette(covered='#0000ff', revealed='#008000', question_mark='#123456')
    assert relative_luminance(palette.covered) < relative_luminance(palette.revealed)
    flat = derive_flat_edges(palette, 0.25)
    assert flat.covered_edge == flat.revealed_edge == '#0000bf'
    darker = derive_rounded_gap(palette, 0.25, 'darker')
    brighter = derive_rounded_gap(palette, 0.25, 'brighter')
    assert darker.gap_background == '#0000bf'
    assert brighter.gap_background == '#40a040'
    for result in (flat, darker, brighter):
        assert (result.covered, result.revealed, result.question_mark) == (
            palette.covered, palette.revealed, palette.question_mark,
        )
    with pytest.raises(ValueError):
        derive_rounded_gap(palette, 0.25, 'other')


@pytest.mark.parametrize('strength', FLAT_EDGE_MIX_RANGE)
def test_flat_edges_are_darker_for_supported_primary_palettes(strength):
    rng = Random(2024)
    palettes = [BoardPalette(covered=a, revealed=b)
                for group in PREDEFINED_SURFACE_PALETTES.values() for a, b in group]
    palettes += [generate_surface_palette(rng, theme=theme)
                 for theme in COLOR_THEME_WEIGHTS for _ in range(20)]
    for palette in palettes:
        result = derive_flat_edges(palette, strength)
        assert result.covered_edge == result.revealed_edge
        edge_luminance = relative_luminance(result.covered_edge)
        assert edge_luminance < min(relative_luminance(palette.covered), relative_luminance(palette.revealed))


@pytest.mark.parametrize('strength', ROUNDED_GAP_MIX_RANGE)
def test_rounded_gap_brightness_for_supported_primary_palettes(strength):
    for group in PREDEFINED_SURFACE_PALETTES.values():
        for covered, revealed in group:
            palette = BoardPalette(covered=covered, revealed=revealed)
            values = [relative_luminance(covered), relative_luminance(revealed)]
            darker = derive_rounded_gap(palette, strength, 'darker')
            brighter = derive_rounded_gap(palette, strength, 'brighter')
            assert relative_luminance(darker.gap_background) < min(values)
            assert relative_luminance(brighter.gap_background) > max(values)


def test_auxiliary_sampling_constants_and_determinism():
    assert FLAT_EDGE_MIX_RANGE == (0.15, 0.40)
    assert ROUNDED_GAP_MIX_RANGE == (0.15, 0.40)
    assert ROUNDED_GAP_DIRECTION_WEIGHTS == {'darker': 0.7, 'brighter': 0.3}
    palette = BoardPalette(covered='#607080', revealed='#e0e8f0', flag_fill='#123456')
    for style in ('flat', 'rounded'):
        first_rng, second_rng = Random(123), Random(123)
        first = [sample_auxiliary_colors(style, palette, first_rng) for _ in range(20)]
        assert first == [sample_auxiliary_colors(style, palette, second_rng) for _ in range(20)]
        for result in first:
            assert (result.covered, result.revealed, result.flag_fill) == (
                palette.covered, palette.revealed, palette.flag_fill,
            )
            if style == 'flat':
                assert result.covered_edge == result.revealed_edge
            else:
                assert result.gap_background is not None


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_auxiliary_default_does_not_consume_randomness(style):
    rng = Random(9)
    state = rng.getstate()
    assert sample_auxiliary_colors(style, None, rng) is None
    assert rng.getstate() == state


@pytest.mark.parametrize('style', ['flat', 'rounded'])
def test_auxiliary_palette_resolves_through_production_renderer(style):
    pytest.importorskip('skia')
    import numpy as np
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    primary = BoardPalette(covered='#777777', revealed='#dddddd', flag_fill='#123456')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    image, metadata = render_board(game, style=style, visible_cells=cells, palette_override=palette)
    repeat, repeated_metadata = render_board(game, style=style, visible_cells=cells, palette_override=palette)
    assert image.tobytes() == repeat.tobytes()
    assert metadata == repeated_metadata
    surfaces = metadata['style_parameters']['effective_palette']['surfaces']
    assert surfaces['covered'] == primary.covered
    assert surfaces['revealed'] == primary.revealed
    if style == 'flat':
        assert surfaces['covered_edge'] == surfaces['revealed_edge'] == palette.covered_edge
    else:
        assert surfaces['gap_background'] == palette.gap_background
    assert metadata['style_parameters']['palette_override']['flag_fill'] == primary.flag_fill


def assert_google_ordering(palette):
    covered = relative_luminance(palette.covered)
    covered_alt = relative_luminance(palette.covered_alt)
    revealed = relative_luminance(palette.revealed)
    revealed_alt = relative_luminance(palette.revealed_alt)
    assert covered_alt < covered
    assert revealed_alt < revealed
    if covered < revealed:
        assert max(covered, covered_alt) < min(revealed, revealed_alt)
    else:
        assert min(covered, covered_alt) > max(revealed, revealed_alt)


def test_google_explicit_derivation_uses_shared_strength_and_covered_boundary():
    palette = BoardPalette(covered='#808080', revealed='#e0e0e0', flag_fill='#123456')
    checkerboard = derive_google_checkerboard(palette, 0.10)
    assert checkerboard.covered_alt == '#737373'
    assert checkerboard.revealed_alt == '#cacaca'
    result = derive_google_boundary(checkerboard, 0.20)
    assert result.boundary == '#5c5c5c'
    assert (result.covered, result.revealed, result.flag_fill) == (
        palette.covered, palette.revealed, palette.flag_fill,
    )
    assert_google_ordering(result)
    with pytest.raises(ValueError, match='requires a covered alternate'):
        derive_google_boundary(palette, 0.2)


@pytest.mark.parametrize('covered,revealed', [('#808080', '#e0e0e0'), ('#808080', '#303030')])
def test_google_light_and_dark_cross_parity(covered, revealed):
    palette = derive_google_checkerboard(BoardPalette(covered=covered, revealed=revealed), 0.1)
    assert_google_ordering(palette)


class FixedUniformRandom(Random):
    def __init__(self, values):
        super().__init__(42)
        self.values = iter(values)

    def uniform(self, a, b):
        result = next(self.values)
        assert a <= result <= b
        return result


def test_google_reduces_an_infeasible_sampled_strength():
    palette = BoardPalette(covered='#b0b0b0', revealed='#c0c0c0')
    with pytest.raises(ValueError, match='incompatible'):
        derive_google_checkerboard(palette, 0.18)
    result = sample_auxiliary_colors('google', palette, FixedUniformRandom([0.18, 0.2]))
    assert_google_ordering(result)
    assert result.covered_alt != mix_rgb(palette.covered, '#000000', 0.18)
    assert result.boundary == mix_rgb(result.covered_alt, '#000000', 0.2)


def test_google_incompatible_palette_fails_explicitly():
    for palette in (BoardPalette(covered='#777777', revealed='#777777'),
                    BoardPalette(covered='#000000', revealed='#ffffff')):
        with pytest.raises(ValueError, match='No feasible Google checkerboard strength'):
            sample_auxiliary_colors('google', palette, FixedUniformRandom([0.18]))


def test_google_constants_and_all_predefined_palettes():
    assert GOOGLE_CHECKERBOARD_MIX_RANGE == (0.04, 0.18)
    assert GOOGLE_BOUNDARY_MIX_RANGE == (0.10, 0.30)
    for group in PREDEFINED_SURFACE_PALETTES.values():
        for covered, revealed in group:
            primary = BoardPalette(covered=covered, revealed=revealed)
            result = sample_auxiliary_colors('google', primary, FixedUniformRandom([0.18, 0.2]))
            assert_google_ordering(result)
            assert result.boundary == mix_rgb(result.covered_alt, '#000000', 0.2)
            assert (result.covered, result.revealed) == (covered, revealed)


@pytest.mark.parametrize('theme', ['light', 'dark'])
def test_google_generated_palettes_and_seeded_sampling(theme):
    primary_rng = Random(321)
    first_rng, second_rng = Random(123), Random(123)
    for _ in range(20):
        primary = generate_surface_palette(primary_rng, theme=theme)
        first = sample_auxiliary_colors('google', primary, first_rng)
        second = sample_auxiliary_colors('google', primary, second_rng)
        assert first == second
        assert_google_ordering(first)
        assert (first.covered, first.revealed) == (primary.covered, primary.revealed)


def test_google_renderer_uses_sampled_auxiliary_colors():
    pytest.importorskip('skia')
    import numpy as np
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import render_board

    primary = BoardPalette(covered='#808080', revealed='#e0e0e0', flag_fill='#123456')
    palette = sample_auxiliary_colors('google', primary, Random(42))
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN, CellState.REVEALED_EMPTY],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY]])
    game = generate_game(rows=2, columns=3, mine_count=0, seed=42)
    image, metadata = render_board(game, style='google', visible_cells=cells, palette_override=palette)
    repeat, repeated_metadata = render_board(game, style='google', visible_cells=cells, palette_override=palette)
    assert image.tobytes() == repeat.tobytes()
    assert metadata == repeated_metadata
    surfaces = metadata['style_parameters']['effective_palette']['surfaces']
    assert surfaces['covered'] == [primary.covered, palette.covered_alt]
    assert surfaces['revealed'] == [primary.revealed, palette.revealed_alt]
    assert surfaces['boundary'] == palette.boundary
    assert metadata['style_parameters']['palette_override']['flag_fill'] == primary.flag_fill


def test_google_can_increase_strength_when_low_strength_quantizes_identically():
    palette = BoardPalette(covered='#000003', revealed='#ffffff')
    with pytest.raises(ValueError, match='incompatible'):
        derive_google_checkerboard(palette, 0.04)
    result = sample_auxiliary_colors('google', palette, FixedUniformRandom([0.04, 0.2]))
    assert result.covered_alt != palette.covered
    assert_google_ordering(result)


def test_original_inventory_and_new_warm_palettes():
    original = {
        'neutral': (('#969696', '#dedede'), ('#b0b0b0', '#eeeeee'), ('#777777', '#bcbcbc'),
                    ('#999da3', '#dfe3e8'), ('#ada498', '#e8e0d5'), ('#92998f', '#dce1d9')),
        'muted': (('#8098af', '#dce6ef'), ('#8da58b', '#dee8d9'), ('#b19ca6', '#e9dfe5'),
                  ('#b9a589', '#ece1d2'), ('#8b9fa0', '#dbe8e8'), ('#9e94b2', '#e5e0ef')),
        'pastel': (('#a9c7e6', '#edf4fc'), ('#b0cab8', '#e7f4e9'),
                   ('#e5b6c8', '#f8e8ee'), ('#c6b5e0', '#f1e9fa')),
        'vibrant': (('#448aca', '#d3e9fa'), ('#86b94b', '#e5f2ce'),
                    ('#cd8053', '#f6e0ce'), ('#a273c6', '#e8dcf5')),
        'dark': (('#626262', '#2c2c2c'), ('#50637b', '#252e3a'),
                 ('#4e6759', '#24332a'), ('#6f5a77', '#33283a')),
    }
    assert all(PREDEFINED_SURFACE_PALETTES[name] == pairs for name, pairs in original.items())
    warm = (('#c49a50', '#f5e6bb'), ('#cf9875', '#f8e2d0'), ('#b8a078', '#ece0c7'),
            ('#999b59', '#e5e8c3'), ('#b97666', '#f0dcd3'), ('#77604b', '#382b23'))
    assert PREDEFINED_SURFACE_PALETTES['warm'] == warm
    for index, (covered, revealed) in enumerate(warm):
        palette = BoardPalette(covered=covered, revealed=revealed)
        assert _valid_surface_palette(palette, 'dark' if index == 5 else 'light')
        assert_google_ordering(sample_auxiliary_colors('google', palette, Random(index)))


def test_classic_explicit_independent_derivation():
    palette = BoardPalette(covered='#808080', revealed='#c0c0c0', flag_fill='#123456')
    result = derive_classic_colors(palette, 0.5, 0.25, 0.5)
    assert result.covered_highlight == '#c0c0c0'
    assert result.covered_edge == '#606060'
    assert result.revealed_edge == '#606060'
    assert (result.covered, result.revealed, result.flag_fill) == (
        palette.covered, palette.revealed, palette.flag_fill,
    )


def test_classic_independent_sampling_and_determinism():
    assert CLASSIC_HIGHLIGHT_MIX_RANGE == (0.15, 0.70)
    assert CLASSIC_SHADOW_MIX_RANGE == (0.15, 0.55)
    assert CLASSIC_REVEALED_EDGE_MIX_RANGE == (0.10, 0.45)
    palette = BoardPalette(covered='#808080', revealed='#c0c0c0', flag_fill='#123456')
    chosen = sample_auxiliary_colors('classic', palette, FixedUniformRandom([0.5, 0.25, 0.3]))
    assert chosen == derive_classic_colors(palette, 0.5, 0.25, 0.3)
    first_rng, second_rng = Random(31), Random(31)
    assert [sample_auxiliary_colors('classic', palette, first_rng) for _ in range(20)] == [
        sample_auxiliary_colors('classic', palette, second_rng) for _ in range(20)
    ]


def test_windows7_endpoint_and_edge_derivation():
    palette = BoardPalette(covered='#808080', revealed='#c0c0c0', flag_fill='#123456')
    result = derive_windows7_colors(palette, 1.0, 0.3, 0.2)
    assert result.covered_dark == '#616161'
    assert result.covered_light == '#949494'
    assert result.revealed_dark == '#a3a3a3'
    assert result.revealed_light == '#c8c8c8'
    assert result.covered_edge == '#5a5a5a'
    assert result.revealed_edge == '#9a9a9a'
    assert (result.covered, result.revealed, result.flag_fill) == (
        palette.covered, palette.revealed, palette.flag_fill,
    )


@pytest.mark.parametrize('multiplier', WINDOWS7_LIGHTING_MULTIPLIER_RANGE)
def test_windows7_shared_multiplier_and_endpoint_order(multiplier):
    palette = BoardPalette(covered='#6080a0', revealed='#b0c0d0')
    result = derive_windows7_colors(palette, multiplier, 0.3, 0.2)
    for role, base, target, strength in (
        ('covered_dark', palette.covered, '#000000', 0.24),
        ('covered_light', palette.covered, '#ffffff', 0.16),
        ('revealed_dark', palette.revealed, '#000000', 0.15),
        ('revealed_light', palette.revealed, '#ffffff', 0.13),
    ):
        assert getattr(result, role) == mix_rgb(base, target, strength * multiplier)
    assert relative_luminance(result.covered_dark) < relative_luminance(palette.covered)
    assert relative_luminance(result.covered_light) > relative_luminance(palette.covered)
    assert relative_luminance(result.revealed_dark) < relative_luminance(palette.revealed)
    assert relative_luminance(result.revealed_light) > relative_luminance(palette.revealed)


def test_windows7_independent_sampling_and_determinism():
    assert WINDOWS7_LIGHTING_MULTIPLIER_RANGE == (0.5, 1.5)
    assert WINDOWS7_COVERED_EDGE_MIX_RANGE == (0.2, 0.6)
    assert WINDOWS7_REVEALED_EDGE_MIX_RANGE == (0.1, 0.4)
    palette = BoardPalette(covered='#808080', revealed='#c0c0c0', question_mark='#123456')
    result = sample_auxiliary_colors('windows7', palette, FixedUniformRandom([1.25, 0.3, 0.2]))
    assert result == derive_windows7_colors(palette, 1.25, 0.3, 0.2)
    first, second = Random(15), Random(15)
    assert [sample_auxiliary_colors('windows7', palette, first) for _ in range(20)] == [
        sample_auxiliary_colors('windows7', palette, second) for _ in range(20)
    ]


def test_microsoft_reference_constants_and_untinted_derivation():
    assert MICROSOFT_GRADIENT_MULTIPLIER_RANGE == (0.5, 1.75)
    assert MICROSOFT_COVERED_EDGE_MIX_RANGE == (0.2, 0.6)
    assert MICROSOFT_REVEALED_EDGE_MIX_RANGE == (0.15, 0.55)
    assert MICROSOFT_GAP_MIX_RANGE == (0.4, 0.8)
    assert MICROSOFT_FLAG_SURFACE_TINT_PROBABILITY == 0.5
    assert MICROSOFT_FLAG_SURFACE_MIX_RANGE == (0.2, 0.6)
    primary = BoardPalette(covered='#808080', revealed='#c0c0c0', flag_fill='#123456')
    result = derive_microsoft_colors(primary, 1.0, 0.4, 0.35, 0.5, 0.0)
    assert result.covered_rim == result.flag_rim == '#646464'
    assert result.revealed_rim == '#9a9a9a'
    assert result.covered_edge == result.flag_edge == '#4d4d4d'
    assert result.revealed_edge == '#7d7d7d'
    assert result.gap_background == '#505050'
    assert result.flag_surface == result.covered == primary.covered
    assert result.revealed == primary.revealed and result.flag_fill == primary.flag_fill


@pytest.mark.parametrize('multiplier', [0.5, 1.0, 1.75])
def test_microsoft_tinted_rims_and_outlines_share_controls(multiplier):
    primary = BoardPalette(covered='#808080', revealed='#c0c0c0')
    result = derive_microsoft_colors(primary, multiplier, 0.3, 0.2, 0.6, 0.5)
    assert result.flag_surface == '#c0b486'
    assert result.covered_rim == mix_rgb(primary.covered, '#000000', 0.22 * multiplier)
    assert result.revealed_rim == mix_rgb(primary.revealed, '#000000', 0.20 * multiplier)
    assert result.flag_rim == mix_rgb(result.flag_surface, '#000000', 0.22 * multiplier)
    assert result.covered_edge == mix_rgb(primary.covered, '#000000', 0.3)
    assert result.flag_edge == mix_rgb(result.flag_surface, '#000000', 0.3)
    assert result.revealed_edge == mix_rgb(primary.revealed, '#000000', 0.2)
    assert result.gap_background == mix_rgb('#a0a0a0', '#000000', 0.6)


@pytest.mark.parametrize('draw,tint', [(0.1, 0.35), (0.9, 0.0)])
def test_microsoft_sampling_controls_and_optional_tint(draw, tint):
    class FixedRandom(FixedUniformRandom):
        def random(self):
            return draw

    values = [1.25, 0.3, 0.2, 0.6] + ([tint] if tint else [])
    primary = BoardPalette(covered='#808080', revealed='#c0c0c0', question_mark='#123456')
    result = sample_auxiliary_colors('microsoft', primary, FixedRandom(values))
    assert result == derive_microsoft_colors(primary, 1.25, 0.3, 0.2, 0.6, tint)
    first, second = Random(15), Random(15)
    assert [sample_auxiliary_colors('microsoft', primary, first) for _ in range(20)] == [
        sample_auxiliary_colors('microsoft', primary, second) for _ in range(20)
    ]
