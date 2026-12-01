"""Flag color sampling, surface contrast and renderer compatibility."""

from random import Random

import numpy as np
import pytest

from synthetic_scenes.minesweeper.color_sampling import contrast_ratio
from synthetic_scenes.minesweeper.contrast import minimum_contrast
from synthetic_scenes.minesweeper.flag_color_sampling import (
    FLAG_COLOR_MODE_WEIGHTS, FLAG_COLOR_RELATIONSHIP_WEIGHTS, FLAG_SATURATION_WEIGHTS,
    FLAG_SATURATION_RANGES, FLAG_MIN_CONTRAST, FLAG_INTERNAL_MIN_CONTRAST,
    FLAG_PAIR_ATTEMPTS, FlagColorSamplingError, adapt_flag_colors, sample_conventional_flag_colors,
    sample_generated_flag_colors, sample_flag_colors,
)
from synthetic_scenes.minesweeper.flag_palettes import CONVENTIONAL_FLAG_PALETTES
from synthetic_scenes.minesweeper.palette import BoardPalette


def assert_valid(colors, spans, *, two_color=True):
    assert minimum_contrast(colors['flag_ink'], spans) >= FLAG_MIN_CONTRAST
    if 'flag_fill' in colors:
        assert minimum_contrast(colors['flag_fill'], spans) >= FLAG_MIN_CONTRAST
        if two_color:
            assert contrast_ratio(colors['flag_fill'], colors['flag_ink']) >= FLAG_INTERNAL_MIN_CONTRAST


def test_constants_and_production_sources():
    from synthetic_scenes.minesweeper.flag_palettes import (
        CLASSIC_FLAG, WINDOWS7_FLAG, GOOGLE_FLAG, MICROSOFT_FLAG, SWALLOWTAIL_FLAG, WAVING_FLAG, INDEPENDENT_FLAG,
    )
    assert CONVENTIONAL_FLAG_PALETTES == (CLASSIC_FLAG, WINDOWS7_FLAG, GOOGLE_FLAG, MICROSOFT_FLAG,
                                          SWALLOWTAIL_FLAG, WAVING_FLAG, INDEPENDENT_FLAG)
    assert len(set(CONVENTIONAL_FLAG_PALETTES)) == 7
    assert FLAG_COLOR_MODE_WEIGHTS == {'conventional': .4, 'monochrome': .3, 'two_color': .3}
    assert FLAG_COLOR_RELATIONSHIP_WEIGHTS == {'monochrome': .25, 'related': .25, 'independent': .5}
    assert FLAG_SATURATION_WEIGHTS == {'neutral': .2, 'muted': .3, 'colorful': .5}
    assert FLAG_SATURATION_RANGES == {'neutral': (0, .12), 'muted': (.12, .45), 'colorful': (.45, 1)}


def test_conventional_valid_pair_and_joint_adaptation():
    spans = ((1.0, 1.0),)
    original = adapt_flag_colors('#000000', '#555555', spans)
    assert original == {'flag_fill': '#000000', 'flag_ink': '#555555'}
    for fill, ink in (('#444444', '#555555'), ('#555555', '#444444')):
        colors = adapt_flag_colors(fill, ink, spans)
        assert_valid(colors, spans)
        assert colors == adapt_flag_colors(fill, ink, spans)
        assert colors['flag_fill'] != colors['flag_ink']
    mono = adapt_flag_colors('#808080', '#808080', ((0.0, 0.0),))
    assert mono['flag_fill'] == mono['flag_ink']
    assert_valid(mono, ((0.0, 0.0),), two_color=False)


def test_outline_only_and_unrelated_palette_roles(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling

    spans = ((1.0, 1.0),)
    roles = adapt_flag_colors(None, '#777777', spans, design='outline')
    assert set(roles) == {'flag_ink'}
    palette = BoardPalette(covered='#777777', revealed='#dddddd', flag_fill='#123456')
    assert palette.model_copy(update=roles).flag_fill == '#123456'
    def no_relationship(*args):
        raise AssertionError('outline must not sample a relationship')
    monkeypatch.setattr(sampling, '_weighted', no_relationship)
    generated = sample_generated_flag_colors(spans, Random(1), design='outline', ink_saturation_category='muted')
    assert set(generated) == {'flag_ink'}
    assert_valid(generated, spans)


@pytest.mark.parametrize('relationship', ['monochrome', 'related', 'independent'])
@pytest.mark.parametrize('spans', [((0.8, 0.8),), ((0.05, 0.05),)])
def test_generated_relationships_are_contrast_valid_and_seeded(relationship, spans):
    options = dict(relationship=relationship, fill_saturation_category='colorful', ink_saturation_category='neutral')
    first = sample_generated_flag_colors(spans, Random(71), **options)
    assert first == sample_generated_flag_colors(spans, Random(71), **options)
    assert_valid(first, spans, two_color=relationship != 'monochrome')
    assert (first['flag_fill'] == first['flag_ink']) == (relationship == 'monochrome')


def test_related_generation_uses_shared_sampled_hue(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling

    original = sampling._sample_foreground
    hues = []
    def record(rng, spans, feasible, hue, category, internal_color=None):
        hues.append(hue)
        return original(rng, spans, feasible, hue, category, internal_color)
    monkeypatch.setattr(sampling, '_sample_foreground', record)
    colors = sample_generated_flag_colors(((0.8, 0.8),), Random(4), relationship='related',
                                          fill_saturation_category='colorful', ink_saturation_category='neutral')
    assert len(hues) >= 2 and hues[-1] == hues[-2]
    assert_valid(colors, ((0.8, 0.8),))


def test_failures_and_bounded_retries(monkeypatch):
    from synthetic_scenes.minesweeper import flag_color_sampling as sampling

    with pytest.raises(ValueError):
        sample_generated_flag_colors(((0.8, 0.8),), Random(1), relationship='other')
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        raise FlagColorSamplingError('failure')
    monkeypatch.setattr(sampling, '_sample_foreground', fail)
    with pytest.raises(FlagColorSamplingError):
        sample_generated_flag_colors(((0.8, 0.8),), Random(1), relationship='independent')
    assert len(calls) == FLAG_PAIR_ATTEMPTS


def test_source_selection_is_uniform_by_choice_and_style_independent():
    class ChoosingRandom:
        def choice(self, values):
            assert values == CONVENTIONAL_FLAG_PALETTES
            return values[0]
    spans = ((1.0, 1.0),)
    assert sample_conventional_flag_colors(spans, ChoosingRandom()) == adapt_flag_colors(*CONVENTIONAL_FLAG_PALETTES[0], spans)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', [None, 'classic', 'triangular', 'rectangular', 'swallowtail', 'waving', 'outline'])
def test_renderer_uses_sampled_flag_roles_without_geometry_change(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import flagged_surface_spans
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=2, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG], [CellState.REVEALED_EMPTY, CellState.FLAG]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = flagged_surface_spans(style, palette)
    from synthetic_scenes.minesweeper.flag_color_sampling import flagged_surface_color
    from synthetic_scenes.minesweeper.renderer import STYLES
    resolved = STYLES[style].resolve_palette(palette) if style == 'microsoft' else None
    background = flagged_surface_color(style, palette.covered, resolved_palette=resolved)
    roles = sample_flag_colors(background, Random(12), design=design)
    actual = palette.model_copy(update=roles)
    options = {'style': style, 'visible_cells': cells, 'flag_design': design}
    baseline, old = render_board(game, palette_override=palette, **options)
    image, new = render_board(game, palette_override=actual, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert new[key] == old[key]
    assert new['style_parameters']['effective_palette']['symbol_overrides'].items() >= roles.items()


def test_single_color_only_background_does_not_fallback_to_monochrome():
    spans = ((0.0, 0.369),)
    mono = sample_generated_flag_colors(spans, Random(4), relationship='monochrome')
    assert_valid(mono, spans, two_color=False)
    with pytest.raises(FlagColorSamplingError):
        sample_generated_flag_colors(spans, Random(4), relationship='independent')
    with pytest.raises(FlagColorSamplingError):
        adapt_flag_colors('#000000', '#ff0000', spans)


@pytest.mark.parametrize('elevated', [False, True])
@pytest.mark.parametrize('style', ['microsoft', 'windows7'])
def test_flag_transforms_and_surface_options_preserve_geometry(style, elevated):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import flagged_surface_spans
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=3, mine_count=0, seed=5)
    cells = np.array([[CellState.HIDDEN, CellState.FLAG, CellState.REVEALED_EMPTY]])
    primary = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
    palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = flagged_surface_spans(style, palette)
    from synthetic_scenes.minesweeper.flag_color_sampling import flagged_surface_color
    from synthetic_scenes.minesweeper.renderer import STYLES
    resolved = STYLES[style].resolve_palette(palette) if style == 'microsoft' else None
    background = flagged_surface_color(style, palette.covered, resolved_palette=resolved)
    roles = sample_flag_colors(background, Random(9), design='waving')
    options = dict(style=style, visible_cells=cells, flag_design='waving',
                   flag_sx=.85, flag_sy=.9, flag_dx=.05, flag_dy=-.03, flag_rotation=10,
                   microsoft_elevation=elevated, windows7_lighting_style='radial')
    baseline, original = render_board(game, palette_override=palette, **options)
    image, result = render_board(game, palette_override=palette.model_copy(update=roles), **options)
    assert image.size == baseline.size
    assert all(result[key] == original[key] for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states'))


def test_empty_constraints_preserve_existing_seeded_behavior():
    spans = ((.8, .8),)
    for relationship in ('monochrome', 'related', 'independent'):
        first_rng, second_rng = Random(71), Random(71)
        first = sample_generated_flag_colors(spans, first_rng, relationship=relationship)
        second = sample_generated_flag_colors(spans, second_rng, relationship=relationship, additional_constraints=())
        assert first == second and first_rng.getstate() == second_rng.getstate()
    for design in (None, 'outline'):
        assert adapt_flag_colors('#444444', '#555555', spans, design=design) == adapt_flag_colors(
            '#444444', '#555555', spans, design=design, additional_constraints=(),
        )
        first_rng, second_rng = Random(5), Random(5)
        assert sample_conventional_flag_colors(spans, first_rng, design=design) == sample_conventional_flag_colors(
            spans, second_rng, design=design, additional_constraints=(),
        )
        assert first_rng.getstate() == second_rng.getstate()


def test_additional_groups_use_individual_thresholds_and_intersection():
    from synthetic_scenes.minesweeper.flag_color_sampling import _additional_constraints, _inputs

    ordinary = ((1, 1),)
    groups = ((((0, 0),), 1.65), (((.6, .6),), 1.65))
    constraints = _additional_constraints(groups)
    spans, feasible = _inputs(ordinary, 'classic', constraints)
    assert spans == ordinary
    assert len(feasible) == 1
    assert feasible[0] == pytest.approx((.0325, .65 / 1.65 - .05))
    # The ordinary threshold is 2.5, but each extra group is only 1.65.
    roles = adapt_flag_colors('#888888', '#888888', ordinary, additional_constraints=groups)
    assert roles == {'flag_fill': '#888888', 'flag_ink': '#888888'}
    assert 1.65 <= minimum_contrast('#888888', ((.6, .6),)) < 2.5
    with pytest.raises(FlagColorSamplingError):
        sample_generated_flag_colors(((0, .35),), Random(1), relationship='monochrome',
                                     additional_constraints=((((1, 1),), 3),))


@pytest.mark.parametrize('relationship', ['monochrome', 'related', 'independent'])
def test_generated_flags_satisfy_all_constraints(relationship):
    spans = ((1, 1),)
    constraints = ((((0, 0),), 1.65),)
    options = dict(relationship=relationship, additional_constraints=constraints,
                   fill_saturation_category='colorful', ink_saturation_category='neutral')
    colors = sample_generated_flag_colors(spans, Random(72), **options)
    assert colors == sample_generated_flag_colors(spans, Random(72), **options)
    assert_valid(colors, spans, two_color=relationship != 'monochrome')
    assert all(minimum_contrast(color, ((0, 0),)) >= 1.65 for color in colors.values())


def test_outline_with_constraints_preserves_fill():
    spans = ((1, 1),)
    constraints = ((((0, 0),), 1.65),)
    conventional = adapt_flag_colors(None, '#000000', spans, design='outline', additional_constraints=constraints)
    generated = sample_generated_flag_colors(spans, Random(8), design='outline',
                                               ink_saturation_category='colorful', additional_constraints=constraints)
    for colors in (conventional, generated):
        assert set(colors) == {'flag_ink'}
        assert minimum_contrast(colors['flag_ink'], spans) >= 2.5
        assert minimum_contrast(colors['flag_ink'], ((0, 0),)) >= 1.65
        palette = BoardPalette(covered='#555555', revealed='#eeeeee', flag_fill='#123456')
        assert palette.model_copy(update=colors).flag_fill == '#123456'


def test_constraints_single_color_only_and_no_quantized_grayscale():
    from synthetic_scenes.minesweeper.color_sampling import relative_luminance
    from synthetic_scenes.minesweeper.flag_color_sampling import _additional_constraints, _inputs

    ordinary = ((0, .369),)
    constraints = ((((0, .2),), 1.65),)
    mono = sample_generated_flag_colors(ordinary, Random(4), relationship='monochrome', additional_constraints=constraints)
    assert mono['flag_fill'] == mono['flag_ink'] == '#ffffff'
    with pytest.raises(FlagColorSamplingError):
        sample_generated_flag_colors(ordinary, Random(4), relationship='independent', additional_constraints=constraints)
    gray = relative_luminance('#aaaaaa')
    groups = ((((0, 0), (.0413, .0413), (.1992, .1992), (.8, .8)), 1.65), (((gray, gray),), 1.65))
    _, feasible = _inputs(((1, 1),), 'outline', _additional_constraints(groups))
    assert len(feasible) == 1
    assert feasible[0] == pytest.approx((.100645, .2492 / 1.65 - .05))
    assert all(not any(a <= relative_luminance('#' + f'{value:02x}' * 3) <= b for a, b in feasible)
               for value in range(256))
    with pytest.raises(FlagColorSamplingError, match='HLS path'):
        adapt_flag_colors(None, '#808080', ((1, 1),), design='outline', additional_constraints=groups)


def test_intersection_preserves_disjoint_regions_and_singletons():
    from synthetic_scenes.minesweeper.flag_color_sampling import _intersection

    assert _intersection(((0, .2), (.4, .6), (.8, 1)), ((.1, .4), (.6, .9))) == (
        (.1, .2), (.4, .4), (.6, .6), (.8, .9),
    )


@pytest.mark.parametrize('fill,ink', [('#222222', '#888888'), ('#888888', '#222222')])
def test_conventional_pair_adapts_jointly_to_additional_constraints(fill, ink):
    from synthetic_scenes.minesweeper.color_sampling import relative_luminance

    spans = ((1, 1),)
    constraints = ((((0, 0),), 1.65),)
    roles = adapt_flag_colors(fill, ink, spans, additional_constraints=constraints)
    assert roles == adapt_flag_colors(fill, ink, spans, additional_constraints=constraints)
    assert_valid(roles, spans)
    assert all(minimum_contrast(color, ((0, 0),)) >= 1.65 for color in roles.values())
    assert roles != {'flag_fill': fill, 'flag_ink': ink}
    assert (relative_luminance(roles['flag_fill']) < relative_luminance(roles['flag_ink'])) == (fill < ink)
    assert roles['flag_fill'] != roles['flag_ink']
