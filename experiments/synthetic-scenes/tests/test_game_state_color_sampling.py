"""Question mark color adaptation and covered-surface sampling."""

from random import Random

import numpy as np
import pytest

from synthetic_scenes.minesweeper.color_sampling import relative_luminance
from synthetic_scenes.minesweeper.contrast import feasible_luminance_ranges, minimum_contrast
from synthetic_scenes.minesweeper.digit_palettes import DIGIT_COLORS, GOOGLE_COLORS, MICROSOFT_COLORS
from synthetic_scenes.minesweeper.game_state_color_sampling import (
    CONVENTIONAL_QUESTION_MARK_COLORS, QUESTION_MARK_COLOR_MODE_WEIGHTS,
    QUESTION_MARK_SATURATION_WEIGHTS, QUESTION_MARK_SATURATION_RANGES, QUESTION_MARK_MIN_CONTRAST,
    QuestionMarkColorSamplingError, adapt_question_mark_color, sample_conventional_question_mark_color,
    sample_generated_question_mark_color, sample_question_mark_color,
)


def test_constants_and_production_fallback_inventory():
    assert QUESTION_MARK_COLOR_MODE_WEIGHTS == {'conventional': .5, 'generated': .5}
    assert QUESTION_MARK_SATURATION_WEIGHTS == {'neutral': .2, 'muted': .3, 'colorful': .5}
    assert QUESTION_MARK_SATURATION_RANGES == {'neutral': (0, .12), 'muted': (.12, .45), 'colorful': (.45, 1)}
    assert QUESTION_MARK_MIN_CONTRAST == 3.0
    assert CONVENTIONAL_QUESTION_MARK_COLORS == (DIGIT_COLORS[6], MICROSOFT_COLORS[6], GOOGLE_COLORS[6])
    assert CONVENTIONAL_QUESTION_MARK_COLORS == ('#000000', '#303030', '#424242')
    assert len(set(CONVENTIONAL_QUESTION_MARK_COLORS)) == 3


def test_conventional_source_selection_uses_one_rng_choice():
    class SelectingRandom:
        def __init__(self, index):
            self.index = index
            self.calls = []
        def choice(self, values):
            self.calls.append(values)
            return values[self.index]
    for index, source in enumerate(CONVENTIONAL_QUESTION_MARK_COLORS):
        rng = SelectingRandom(index)
        assert sample_conventional_question_mark_color(((1.0, 1.0),), rng) == source
        assert rng.calls == [CONVENTIONAL_QUESTION_MARK_COLORS]
    assert sample_conventional_question_mark_color(((0.5, 0.5),), Random(42)) == (
        sample_conventional_question_mark_color(((0.5, 0.5),), Random(42))
    )


def test_adaptation_dark_bright_and_nearest_regions():
    assert adapt_question_mark_color('#0000FF', ((1, 1),)) == '#0000FF'
    assert adapt_question_mark_color('#ffffff', ((1, 1),)) == '#949494'
    assert adapt_question_mark_color('#000000', ((0, 0),)) == '#5a5a5a'
    assert adapt_question_mark_color('#888888', ((.2, .2),)) > '#888888'
    assert adapt_question_mark_color('#666666', ((.2, .2),)) < '#666666'
    for color, spans in (('#aa4466', ((.05, .05),)), ('#000000', ((.01, .01), (.9, .9)))):
        result = adapt_question_mark_color(color, spans)
        assert result == adapt_question_mark_color(color, spans)
        assert minimum_contrast(result, spans) >= QUESTION_MARK_MIN_CONTRAST


def test_adaptation_reports_mathematical_and_quantization_failure():
    with pytest.raises(QuestionMarkColorSamplingError, match='No feasible'):
        adapt_question_mark_color('#808080', ((0, 1),))
    # The 3:1 feasible interval is [0.1005, 0.101], with no grayscale
    # quantized RGB value between #595959 and #5a5a5a.
    spans = ((1 / 6000, 1 / 6000), (.403, .403))
    feasible = feasible_luminance_ranges(spans, QUESTION_MARK_MIN_CONTRAST)
    assert len(feasible) == 1 and feasible[0] == pytest.approx((.1005, .101))
    assert relative_luminance('#595959') < feasible[0][0]
    assert relative_luminance('#5a5a5a') > feasible[0][1]
    with pytest.raises(QuestionMarkColorSamplingError, match='No quantized'):
        adapt_question_mark_color('#808080', spans)
    with pytest.raises(ValueError):
        adapt_question_mark_color('#invalid', ((1, 1),))


@pytest.mark.parametrize('category', ['neutral', 'muted', 'colorful'])
@pytest.mark.parametrize('spans', [((.8, .8),), ((.05, .05),), ((.01, .01), (.9, .9))])
def test_generated_colors_are_valid_and_seeded(category, spans):
    first = sample_generated_question_mark_color(spans, Random(24), saturation_category=category)
    assert first == sample_generated_question_mark_color(spans, Random(24), saturation_category=category)
    assert minimum_contrast(first, spans) >= QUESTION_MARK_MIN_CONTRAST


def test_bounded_retries_and_empty_range(monkeypatch):
    from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
    calls = []
    def invalid(*args):
        calls.append(1)
        return '#ffffff'
    monkeypatch.setattr(sampling, '_quantized_hls', invalid)
    with pytest.raises(QuestionMarkColorSamplingError, match='Could not sample'):
        sample_generated_question_mark_color(((1, 1),), Random(1), saturation_category='neutral')
    assert len(calls) == sampling.DIGIT_COLOR_ATTEMPTS * sampling.DIGIT_LIGHTNESS_ATTEMPTS
    with pytest.raises(QuestionMarkColorSamplingError, match='No feasible'):
        sample_generated_question_mark_color(((0, 1),), Random(1))
    with pytest.raises(ValueError):
        sample_generated_question_mark_color(((1, 1),), Random(1), saturation_category='invalid')


def test_mode_dispatch_and_failure_propagation(monkeypatch):
    from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
    class FixedMode:
        def __init__(self, mode): self.mode = mode
        def choices(self, population, weights=None, *, k=1):
            assert tuple(population) == tuple(QUESTION_MARK_COLOR_MODE_WEIGHTS)
            return [self.mode]
    spans = ((1, 1),)
    for mode, name in (('conventional', 'sample_conventional_question_mark_color'),
                       ('generated', 'sample_generated_question_mark_color')):
        with monkeypatch.context() as patch:
            patch.setattr(sampling, name, lambda *args, **kwargs: '#123456')
            assert sample_question_mark_color(spans, FixedMode(mode)) == '#123456'
    def fail(*args, **kwargs):
        raise QuestionMarkColorSamplingError('incompatible')
    monkeypatch.setattr(sampling, 'sample_generated_question_mark_color', fail)
    with pytest.raises(QuestionMarkColorSamplingError, match='incompatible'):
        sample_question_mark_color(spans, FixedMode('generated'))


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('appearance', ['default', 'light', 'dark'])
def test_covered_surface_sampling_and_renderer_fallback(style, appearance, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.color_sampling import sample_auxiliary_colors
    from synthetic_scenes.minesweeper.contrast import covered_surface_spans
    from synthetic_scenes.minesweeper.palette import BoardPalette

    if appearance == 'default':
        palette = None
    else:
        primary = (BoardPalette(covered='#c0c0c0', revealed='#eeeeee') if appearance == 'light'
                   else BoardPalette(covered='#505050', revealed='#242424'))
        palette = sample_auxiliary_colors(style, primary, Random(42))
    spans = covered_surface_spans(style, palette)
    if not feasible_luminance_ranges(spans, QUESTION_MARK_MIN_CONTRAST):
        with pytest.raises(QuestionMarkColorSamplingError):
            sample_generated_question_mark_color(spans, Random(33))
        return
    color = sample_generated_question_mark_color(spans, Random(33))
    assert minimum_contrast(color, spans) >= QUESTION_MARK_MIN_CONTRAST
    cells = np.array([[CellState.HIDDEN, CellState.QUESTION_MARK]])
    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    digit_palette = ['#123456'] * 8
    options = dict(style=style, visible_cells=cells, digit_palette=digit_palette,
                   font_sx=.9, font_sy=.85, font_dx=.05, font_dy=-.05)
    inks = []
    original = renderer.font_text
    def record(canvas, value, *args, **kwargs):
        if value == '?': inks.append(args[3])
        return original(canvas, value, *args, **kwargs)
    monkeypatch.setattr(renderer, 'font_text', record)
    baseline, before = renderer.render_board(game, palette_override=palette, **options)
    assert inks == ['#123456']
    if palette is None:
        palette = BoardPalette(covered='#c0c0c0', revealed='#eeeeee')
        # Geometry is checked against the same explicit surface below.
        baseline, before = renderer.render_board(game, palette_override=palette, **options)
    inks.clear()
    image, after = renderer.render_board(game, palette_override=palette.model_copy(update={'question_mark': color}), **options)
    assert inks == [color]
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]
    assert after['style_parameters']['effective_palette']['question_mark'] == color


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_unmodified_default_and_custom_digit_seven_fallback(style, monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.digit_palettes import STYLE_PALETTES

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.QUESTION_MARK]])
    inks = []
    original = renderer.font_text
    def record(canvas, value, *args, **kwargs):
        if value == '?': inks.append(args[3])
        return original(canvas, value, *args, **kwargs)
    monkeypatch.setattr(renderer, 'font_text', record)
    baseline, before = renderer.render_board(game, style=style, visible_cells=cells)
    unchanged, after = renderer.render_board(game, style=style, visible_cells=cells, palette_override=None)
    assert baseline.tobytes() == unchanged.tobytes() and before == after
    assert inks == [STYLE_PALETTES.get(style, DIGIT_COLORS)[6]] * 2
    inks.clear()
    renderer.render_board(game, style=style, visible_cells=cells, digit_palette=['#123456'] * 8)
    assert inks == ['#123456']


def test_generated_singleton_feasible_range():
    # Against a continuous [0, .3] background, only white meets 3:1.
    spans = ((0.0, 0.3),)
    result = sample_generated_question_mark_color(spans, Random(19), saturation_category='colorful')
    assert result == '#ffffff'
    assert minimum_contrast(result, spans) >= QUESTION_MARK_MIN_CONTRAST


def test_oklab_reference_values_and_distance():
    from synthetic_scenes.minesweeper.color_sampling import rgb_to_oklab, oklab_color_distance

    assert rgb_to_oklab('#000000') == pytest.approx((0, 0, 0), abs=1e-7)
    assert rgb_to_oklab('#ffffff') == pytest.approx((1, 0, 0), abs=1e-6)
    assert rgb_to_oklab('#ff0000') == pytest.approx((.627955, .224863, .125846), abs=1e-5)
    assert rgb_to_oklab('#00ff00') == pytest.approx((.866440, -.233888, .179498), abs=1e-5)
    assert rgb_to_oklab('#0000ff') == pytest.approx((.452014, -.032457, -.311528), abs=1e-5)
    assert oklab_color_distance('#ff0000', '#ff0000') == 0
    assert oklab_color_distance('#ff0000', '#00ff00') == oklab_color_distance('#00ff00', '#ff0000')
    assert oklab_color_distance('#ff0000', '#00ff00') > .1
    with pytest.raises(ValueError):
        rgb_to_oklab('#invalid')


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_revealed_representative_colors(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.contrast import revealed_surface_colors
    from synthetic_scenes.minesweeper.palette import BoardPalette

    default = revealed_surface_colors(style)
    assert default and default == revealed_surface_colors(style)
    assert len(default) == len(set(default))
    palette = BoardPalette(covered='#777777', revealed='#dddddd')
    custom = revealed_surface_colors(style, palette)
    assert custom and all(len(color) == 7 and color.startswith('#') for color in custom)
    if style == 'google':
        explicit = palette.model_copy(update={'revealed_alt': '#aabbcc'})
        assert revealed_surface_colors(style, explicit) == ('#dddddd', '#aabbcc')
    if style == 'microsoft':
        explicit = palette.model_copy(update={'revealed_rim': '#333333'})
        colors = revealed_surface_colors(style, explicit)
        assert colors[0] == '#dddddd' and colors[-1] == '#333333' and len(colors) == 9
    if style == 'windows7':
        from synthetic_scenes.minesweeper.styles.windows7 import revealed_gradient_colors, highlight_multiplier
        explicit = palette.model_copy(update={'revealed_dark': '#333333', 'revealed_light': '#777777'})
        colors = revealed_surface_colors(style, explicit)
        assert '#333333' in colors and '#777777' in colors
        assert revealed_gradient_colors('#333333', highlight_multiplier(explicit.revealed))[0] in colors
        assert revealed_gradient_colors('#777777', highlight_multiplier(explicit.revealed))[0] in colors


def test_explosion_constraints_and_separation():
    from synthetic_scenes.minesweeper.game_state_color_sampling import exploded_color_is_valid

    colors, spans = ('#ffffff',), ((1.0, 1.0),)
    assert exploded_color_is_valid('#e45b50', colors, '#000000', revealed_spans=spans, design='naval')
    assert not exploded_color_is_valid('#ffffff', colors, '#000000', revealed_spans=spans, design='naval')
    assert not exploded_color_is_valid('#000000', colors, '#000000', revealed_spans=spans, design='naval')
    assert not exploded_color_is_valid('#e45b50', ('#ffffff', '#e45b50'), '#000000',
                                       revealed_spans=spans, design='naval')
    assert not exploded_color_is_valid('#999999', colors, '#777777', revealed_spans=spans, design='shaded')


def test_explosion_adaptation_and_no_structural_luminance_range():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        EXPLODED_FILL, ExplodedColorSamplingError, adapt_exploded_color, exploded_color_is_valid,
    )

    colors, spans = ('#ffffff',), ((1.0, 1.0),)
    assert adapt_exploded_color(EXPLODED_FILL, colors, '#000000', revealed_spans=spans, design='naval') == EXPLODED_FILL
    result = adapt_exploded_color('#ffffff', colors, '#000000', revealed_spans=spans, design='naval')
    assert result == adapt_exploded_color('#ffffff', colors, '#000000', revealed_spans=spans, design='naval')
    assert exploded_color_is_valid(result, colors, '#000000', revealed_spans=spans, design='naval')
    with pytest.raises(ExplodedColorSamplingError, match='No feasible'):
        adapt_exploded_color('#e45b50', colors, '#000000', revealed_spans=spans, style='windows7')
    with pytest.raises(ExplodedColorSamplingError, match='ordinary revealed'):
        adapt_exploded_color('#e45b50', ('#000000',), '#000000', revealed_spans=((0, 0),), design='naval')


def test_warm_hue_sampling_is_width_weighted():
    from synthetic_scenes.minesweeper.game_state_color_sampling import _explosion_hue
    class FixedRandom:
        def __init__(self, value): self.value = value
        def random(self): return self.value
    assert _explosion_hue(FixedRandom(0), 'warm') == 0
    assert _explosion_hue(FixedRandom(.4), 'warm') == pytest.approx(30 / 360)
    assert _explosion_hue(FixedRandom(.8), 'warm') == pytest.approx(345 / 360)
    assert _explosion_hue(FixedRandom(.9), 'warm') == pytest.approx(352.5 / 360)
    assert _explosion_hue(FixedRandom(.5), 'unrestricted') == .5


@pytest.mark.parametrize('mode', ['warm', 'unrestricted'])
@pytest.mark.parametrize('category', ['neutral', 'muted', 'colorful'])
def test_generated_explosion_colors_are_seeded_and_valid(mode, category):
    from synthetic_scenes.minesweeper.game_state_color_sampling import sample_generated_exploded_color, exploded_color_is_valid
    colors, spans = ('#ffffff',), ((1.0, 1.0),)
    options = dict(revealed_spans=spans, mode=mode, design='naval', saturation_category=category)
    first = sample_generated_exploded_color(colors, '#000000', Random(52), **options)
    assert first == sample_generated_exploded_color(colors, '#000000', Random(52), **options)
    assert exploded_color_is_valid(first, colors, '#000000', revealed_spans=spans, design='naval')


def test_explosion_modes_and_bounded_failure(monkeypatch):
    from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
    class FixedMode:
        def __init__(self, mode): self.mode = mode
        def choices(self, population, weights=None, *, k=1):
            assert tuple(population) == tuple(sampling.EXPLODED_COLOR_MODE_WEIGHTS)
            return [self.mode]
    for mode in ('conventional', 'warm', 'unrestricted'):
        name = 'sample_conventional_exploded_color' if mode == 'conventional' else 'sample_generated_exploded_color'
        with monkeypatch.context() as patch:
            patch.setattr(sampling, name, lambda *args, **kwargs: '#123456')
            assert sampling.sample_exploded_color(('#ffffff',), '#000000', FixedMode(mode),
                                                   revealed_spans=((1, 1),), design='naval') == '#123456'
    monkeypatch.setattr(sampling, '_explosion_valid', lambda *args: False)
    with pytest.raises(sampling.ExplodedColorSamplingError, match='Could not sample'):
        sampling.sample_generated_exploded_color(('#ffffff',), '#000000', Random(2),
            revealed_spans=((1, 1),), design='naval', mode='warm', saturation_category='muted')


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_explosion_renderer_geometry_and_default(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.EXPLODED_MINE]])
    options = dict(style=style, visible_cells=cells, mine_design=design, mine_sx=.9, mine_rotation=10)
    baseline, old = render_board(game, **options)
    unchanged, same = render_board(game, palette_override=None, **options)
    assert unchanged.tobytes() == baseline.tobytes() and same == old
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#111111', exploded_fill='#55aa66')
    image, result = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert result[key] == old[key]
    assert result['style_parameters']['effective_palette']['symbol_overrides']['exploded_fill'] == '#55aa66'


def test_explosion_fixed_hls_incompatibility_without_mode_switch():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        ExplodedColorSamplingError, adapt_exploded_color,
    )
    # Each grayscale candidate exactly matches one representative. The mine
    # still contrasts with the independently supplied white revealed span.
    grays = tuple('#' + f'{level:02x}' * 3 for level in range(256))
    with pytest.raises(ExplodedColorSamplingError, match='fixed HLS'):
        adapt_exploded_color('#808080', grays, '#000000', revealed_spans=((1, 1),), design='naval')


@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_explosion_reuses_mine_structural_spans(design):
    from synthetic_scenes.minesweeper.mine_color_sampling import structural_mine_spans, mine_color_is_valid
    from synthetic_scenes.minesweeper.game_state_color_sampling import exploded_color_is_valid

    ordinary = ((1, 1),)
    body = '#000000'
    mine_spans = structural_mine_spans(body, design=design)
    fill = '#eeeeee'
    assert mine_color_is_valid(body, ordinary, design=design)
    assert minimum_contrast(fill, mine_spans) >= 2.5
    assert exploded_color_is_valid(fill, ('#ffffff',), body, revealed_spans=ordinary, design=design) is False


def test_explosion_sources_and_explicit_hue_validation():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        CONVENTIONAL_EXPLODED_COLORS, EXPLODED_COLOR_MODE_WEIGHTS, EXPLODED_MIN_COLOR_DISTANCE,
        EXPLODED_SATURATION_WEIGHTS, EXPLODED_SATURATION_RANGES, sample_generated_exploded_color,
    )
    from synthetic_scenes.minesweeper.game_state_colors import EXPLODED_FILL
    assert CONVENTIONAL_EXPLODED_COLORS == (EXPLODED_FILL,) == ('#e45b50',)
    assert EXPLODED_COLOR_MODE_WEIGHTS == {'conventional': .5, 'warm': .3, 'unrestricted': .2}
    assert EXPLODED_SATURATION_WEIGHTS == {'neutral': .1, 'muted': .3, 'colorful': .6}
    assert EXPLODED_SATURATION_RANGES == {'neutral': (0, .12), 'muted': (.12, .45), 'colorful': (.45, 1)}
    assert EXPLODED_MIN_COLOR_DISTANCE == .1
    with pytest.raises(ValueError):
        sample_generated_exploded_color(('#ffffff',), '#000000', Random(1), revealed_spans=((1, 1),),
                                         design='naval', mode='warm', hue_degrees=180)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
def test_legacy_explosion_renderer_compatibility(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.EXPLODED_MINE]])
    baseline, before = render_board(game, style=style, visible_cells=cells)
    image, after = render_board(game, style=style, visible_cells=cells,
                                palette_override=BoardPalette(covered='#777777', revealed='#eeeeee',
                                                             mine_body='#000000', exploded_fill='#e45b50'))
    assert baseline.size == image.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]


def test_oklab_chromatic_separation_with_similar_luminance():
    from synthetic_scenes.minesweeper.color_sampling import oklab_color_distance, relative_luminance
    red, green = '#ff0000', '#009500'
    assert abs(relative_luminance(red) - relative_luminance(green)) < .01
    assert oklab_color_distance(red, green) > .1


def test_wrong_flag_defaults_and_constants():
    from synthetic_scenes.minesweeper.game_state_colors import WRONG_FLAG_CROSS
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        CONVENTIONAL_WRONG_FLAG_COLORS, WRONG_FLAG_COLOR_MODE_WEIGHTS, WRONG_FLAG_WARM_HUE_RANGES,
        WRONG_FLAG_SATURATION_WEIGHTS, WRONG_FLAG_SATURATION_RANGES,
        WRONG_FLAG_SURFACE_MIN_CONTRAST, WRONG_FLAG_MINE_MIN_CONTRAST,
    )
    assert CONVENTIONAL_WRONG_FLAG_COLORS == (WRONG_FLAG_CROSS,) == ('#ee2222',)
    assert WRONG_FLAG_COLOR_MODE_WEIGHTS == {'conventional': .5, 'warm': .3, 'unrestricted': .2}
    assert WRONG_FLAG_WARM_HUE_RANGES == ((0, 60), (345, 360))
    assert WRONG_FLAG_SATURATION_WEIGHTS == {'neutral': .1, 'muted': .3, 'colorful': .6}
    assert WRONG_FLAG_SATURATION_RANGES == {'neutral': (0, .12), 'muted': (.12, .45), 'colorful': (.45, 1)}
    assert WRONG_FLAG_SURFACE_MIN_CONTRAST == WRONG_FLAG_MINE_MIN_CONTRAST == 1.65


def test_wrong_flag_feasible_intersection_and_separate_thresholds():
    from synthetic_scenes.minesweeper.game_state_color_sampling import wrong_flag_feasible_ranges

    result = wrong_flag_feasible_ranges(((1, 1),), '#000000', design='naval',
                                         surface_min_contrast=3, mine_min_contrast=2)
    assert len(result) == 1 and result[0] == pytest.approx((.05, .3))
    # A broad surface allows only bright cross colors; a white mine allows
    # only dark ones, so the two individually nonempty ranges do not overlap.
    assert feasible_luminance_ranges(((0, .35),), 1.65)
    assert feasible_luminance_ranges(((1, 1),), 1.65)
    assert wrong_flag_feasible_ranges(((0, .35),), '#ffffff', design='naval') == ()


def test_wrong_flag_dual_contrast_and_structural_gradient():
    from synthetic_scenes.minesweeper.game_state_color_sampling import wrong_flag_color_is_valid
    white = ((1, 1),)
    assert wrong_flag_color_is_valid('#808080', white, '#000000', design='naval')
    assert not wrong_flag_color_is_valid('#000000', white, '#000000', design='naval')
    assert not wrong_flag_color_is_valid('#ffffff', white, '#000000', design='naval')
    gray = ((relative_luminance('#777777'),) * 2,)
    assert not wrong_flag_color_is_valid('#777777', gray, '#777777', design='naval')
    assert wrong_flag_color_is_valid('#292929', white, '#777777', design='naval')
    assert not wrong_flag_color_is_valid('#292929', white, '#777777', style='windows7')


def test_wrong_flag_adaptation_and_fixed_hls_incompatibility():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        WrongFlagColorSamplingError, adapt_wrong_flag_color, wrong_flag_color_is_valid, wrong_flag_feasible_ranges,
    )
    spans = ((1, 1),)
    assert adapt_wrong_flag_color('#808080', spans, '#000000', design='naval') == '#808080'
    for source in ('#000000', '#ffffff'):
        adapted = adapt_wrong_flag_color(source, spans, '#000000', design='naval')
        assert adapted == adapt_wrong_flag_color(source, spans, '#000000', design='naval')
        assert wrong_flag_color_is_valid(adapted, spans, '#000000', design='naval')
    with pytest.raises(WrongFlagColorSamplingError, match='intersection'):
        adapt_wrong_flag_color('#ee2222', ((0, .35),), '#ffffff', design='naval')
    # The black surface eliminates the dark alternative. The 0.8 surface
    # and #aaaaaa mine eliminate brighter alternatives, leaving a narrow
    # interval strictly between grayscale #595959 and #5a5a5a.
    spans = ((0.0, 0.0), (.0413, .0413), (.1992, .1992), (.8, .8))
    feasible = wrong_flag_feasible_ranges(spans, '#aaaaaa', design='naval')
    assert len(feasible) == 1
    assert feasible[0][0] == pytest.approx(.100645)
    assert feasible[0][1] == pytest.approx(.2492 / 1.65 - .05)
    assert relative_luminance('#595959') < feasible[0][0] < feasible[0][1] < relative_luminance('#5a5a5a')
    with pytest.raises(WrongFlagColorSamplingError, match='fixed HLS'):
        adapt_wrong_flag_color('#808080', spans, '#aaaaaa', design='naval')


@pytest.mark.parametrize('mode', ['warm', 'unrestricted'])
@pytest.mark.parametrize('category', ['neutral', 'muted', 'colorful'])
def test_generated_wrong_flag_cross(mode, category):
    from synthetic_scenes.minesweeper.game_state_color_sampling import sample_generated_wrong_flag_color, wrong_flag_color_is_valid
    spans = ((1, 1),)
    options = dict(mode=mode, design='naval', saturation_category=category)
    first = sample_generated_wrong_flag_color(spans, '#000000', Random(42), **options)
    assert first == sample_generated_wrong_flag_color(spans, '#000000', Random(42), **options)
    assert wrong_flag_color_is_valid(first, spans, '#000000', design='naval')


def test_wrong_flag_hue_weights_and_dispatch(monkeypatch):
    from synthetic_scenes.minesweeper import game_state_color_sampling as sampling
    class FixedRandom:
        def __init__(self, value): self.value = value
        def random(self): return self.value
    assert sampling._angular_hue(FixedRandom(.4), sampling.WRONG_FLAG_WARM_HUE_RANGES) == pytest.approx(30 / 360)
    assert sampling._angular_hue(FixedRandom(.8), sampling.WRONG_FLAG_WARM_HUE_RANGES) == pytest.approx(345 / 360)
    for mode in ('conventional', 'warm', 'unrestricted'):
        name = 'sample_conventional_wrong_flag_color' if mode == 'conventional' else 'sample_generated_wrong_flag_color'
        with monkeypatch.context() as patch:
            patch.setattr(sampling, name, lambda *args, **kwargs: '#123456')
            assert sampling.sample_wrong_flag_color(((1, 1),), '#000000', Random(1),
                                                     mode=mode, design='naval') == '#123456'
    with pytest.raises(ValueError):
        sampling.sample_generated_wrong_flag_color(((1, 1),), '#000000', Random(1),
                                                    mode='warm', design='naval', hue_degrees=180)
    monkeypatch.setattr(sampling, '_wrong_flag_valid', lambda *args: False)
    with pytest.raises(sampling.WrongFlagColorSamplingError, match='Could not sample'):
        sampling.sample_generated_wrong_flag_color(((1, 1),), '#000000', Random(1),
                                                    mode='warm', design='naval', saturation_category='muted')


def test_wrong_flag_cross_geometry_and_order(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState
    from synthetic_scenes.minesweeper.game_state_colors import WRONG_FLAG_CROSS

    events = []
    monkeypatch.setattr(renderer, 'draw_mine', lambda *args, **kwargs: events.append(('mine',)))
    monkeypatch.setattr(renderer, 'line', lambda canvas, start, end, color, width: events.append((start, end, color, width)))
    renderer._draw_content(None, 10, 20, 40, CellState.WRONG_FLAG, None, ['#000000'] * 8,
                           False, 'classic', 'classic', {}, 1, 1, 0, 0, {}, {})
    assert events == [('mine',), ((18, 28), (42, 52), WRONG_FLAG_CROSS, 2.6),
                      ((42, 28), (18, 52), WRONG_FLAG_CROSS, 2.6)]


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])
@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_wrong_flag_renderer_geometry_and_defaults(style, design):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.palette import BoardPalette
    from synthetic_scenes.minesweeper.renderer import render_board

    game = generate_game(rows=1, columns=2, mine_count=0, seed=42)
    cells = np.array([[CellState.MINE, CellState.WRONG_FLAG]])
    options = dict(style=style, visible_cells=cells, mine_design=design, mine_sx=.9, mine_rotation=10)
    baseline, before = render_board(game, **options)
    unchanged, same = render_board(game, palette_override=None, **options)
    assert unchanged.tobytes() == baseline.tobytes() and same == before
    palette = BoardPalette(covered='#777777', revealed='#eeeeee', mine_body='#111111', wrong_flag_cross='#55aa66')
    image, after = render_board(game, palette_override=palette, **options)
    assert image.size == baseline.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert after[key] == before[key]
    assert after['style_parameters']['effective_palette']['symbol_overrides']['wrong_flag_cross'] == '#55aa66'


def test_wrong_flag_legacy_gradient_blocks_otherwise_feasible_cross():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        WrongFlagColorSamplingError, wrong_flag_feasible_ranges, adapt_wrong_flag_color,
    )
    spans = ((0, .1),)
    assert feasible_luminance_ranges(spans, 1.65)
    assert wrong_flag_feasible_ranges(spans, '#777777', design='naval')
    assert wrong_flag_feasible_ranges(spans, '#777777', style='windows7') == ()
    with pytest.raises(WrongFlagColorSamplingError, match='intersection'):
        adapt_wrong_flag_color('#ee2222', spans, '#777777', style='windows7')


def test_wrong_flag_conventional_source_uses_caller_rng():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        CONVENTIONAL_WRONG_FLAG_COLORS, adapt_wrong_flag_color, sample_conventional_wrong_flag_color,
    )
    class SourceRng:
        def __init__(self): self.calls = []
        def choice(self, values):
            self.calls.append(values)
            return values[0]
    rng = SourceRng()
    spans = ((1, 1),)
    result = sample_conventional_wrong_flag_color(spans, '#000000', rng, design='naval')
    assert result == adapt_wrong_flag_color(CONVENTIONAL_WRONG_FLAG_COLORS[0], spans, '#000000', design='naval')
    assert rng.calls == [CONVENTIONAL_WRONG_FLAG_COLORS]


def test_flag_over_mine_style_applicability_and_constraints():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        FLAG_OVER_MINE_MIN_CONTRAST, FLAG_OVER_MINE_SURFACE_MIN_CONTRAST, flag_over_mine_constraints,
    )
    from synthetic_scenes.minesweeper.mine_color_sampling import structural_mine_spans

    revealed = ((1.0, 1.0),)
    assert FLAG_OVER_MINE_MIN_CONTRAST == FLAG_OVER_MINE_SURFACE_MIN_CONTRAST == 1.65
    assert flag_over_mine_constraints('windows7', revealed, '#000000', mine_design='naval') == ()
    for style in ('classic', 'microsoft', 'google', 'flat', 'rounded'):
        assert flag_over_mine_constraints(style, revealed, '#000000', mine_design='naval', enabled=True) == ()
    constraints = flag_over_mine_constraints('windows7', revealed, '#000000', mine_design='shaded', enabled=True)
    assert constraints == ((revealed, 1.65), (structural_mine_spans('#000000', design='shaded', style='windows7'), 1.65))
    with pytest.raises(ValueError):
        flag_over_mine_constraints('unknown', revealed, '#000000', enabled=True)


@pytest.mark.parametrize('design', ['naval', 'rounded_spikes', 'cartoon_bomb', 'circle', 'outline', 'gear', 'shaded', 'flower'])
def test_compound_constraints_reuse_mine_structure(design):
    from synthetic_scenes.minesweeper.game_state_color_sampling import flag_over_mine_constraints
    from synthetic_scenes.minesweeper.mine_color_sampling import structural_mine_spans

    constraints = flag_over_mine_constraints('windows7', ((1, 1),), '#000000', mine_design=design, enabled=True)
    assert constraints[1][0] == structural_mine_spans('#000000', design=design, style='windows7')
    if design in ('flower', 'shaded'):
        assert len(constraints[1][0]) == 2


def test_legacy_compound_structure_and_complete_validation():
    from synthetic_scenes.minesweeper.game_state_color_sampling import (
        flag_over_mine_constraints, flag_over_mine_colors_are_valid,
    )
    from synthetic_scenes.minesweeper.mine_color_sampling import structural_mine_spans
    from synthetic_scenes.minesweeper.flag_color_sampling import sample_generated_flag_colors

    flagged, revealed = ((1, 1),), ((1, 1),)
    groups = flag_over_mine_constraints('windows7', revealed, '#000000', mine_design='naval', enabled=True)
    roles = sample_generated_flag_colors(flagged, Random(42), relationship='independent', additional_constraints=groups)
    assert flag_over_mine_colors_are_valid('windows7', flagged, revealed, '#000000', roles,
                                            mine_design='naval', enabled=True)
    assert not flag_over_mine_colors_are_valid('windows7', flagged, revealed, '#000000',
                                               {'flag_fill': '#000000', 'flag_ink': '#555555'},
                                               mine_design='naval', enabled=True)
    assert flag_over_mine_colors_are_valid('windows7', flagged, revealed, '#000000',
                                            {'flag_ink': '#777777'}, flag_design='outline',
                                            mine_design='naval', enabled=True)
    legacy = flag_over_mine_constraints('windows7', ((0, 0),), '#ffffff', enabled=True)
    assert legacy[1][0] == structural_mine_spans('#ffffff', style='windows7')
    assert len(legacy[1][0]) == 3


def test_legacy_windows7_flag_backing_and_order(monkeypatch):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper import symbols
    calls = []
    monkeypatch.setattr(symbols, 'flag', lambda *args, **kwargs: calls.append((args, kwargs)))
    symbols.draw_flag(None, 10, 20, 40, 'windows7', fill='#112233', ink='#445566')
    assert len(calls) == 2
    assert calls[0][1] == {'fill': '#ffffff', 'ink': '#d9f1ff'}
    assert calls[1][1] == {'fill': '#112233', 'ink': '#445566'}
    assert calls[0][0][1:] == (10, 20, 40)
    assert calls[1][0][1:] == pytest.approx((12.2, 21.4, 35.6))


@pytest.mark.parametrize('flag_design,mine_design', [(None, None), ('waving', 'shaded')])
def test_windows7_flag_over_mine_rendering_contract(monkeypatch, flag_design, mine_design):
    pytest.importorskip('skia')
    from copy import deepcopy
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game, get_visible_cells
    from synthetic_scenes.minesweeper.palette import BoardPalette

    game = generate_game(rows=3, columns=3, mine_count=3, status='lost', progress=.3, seed=42)
    position = next(tuple(map(int, point)) for point in np.argwhere(game['board'] == -1)
                    if tuple(point) != game['triggered_mine'])
    game['flags'][:] = False
    game['flags'][position] = True
    events = []
    original_flag, original_mine = renderer.draw_flag, renderer.draw_mine
    def flag(*args, **kwargs):
        events.append(('flag', args[1:3], kwargs))
        return original_flag(*args, **kwargs)
    def mine(*args, **kwargs):
        events.append(('mine', args[1:3], kwargs))
        return original_mine(*args, **kwargs)
    monkeypatch.setattr(renderer, 'draw_flag', flag)
    monkeypatch.setattr(renderer, 'draw_mine', mine)
    options = dict(style='windows7', cell_size=40, flag_design=flag_design, mine_design=mine_design)
    if flag_design is not None:
        options.update(flag_dx=.05, flag_rotation=10, mine_dx=-.05, mine_rotation=-10)
    visible = get_visible_cells(game)
    assert visible[position] == CellState.FLAG
    image, before = renderer.render_board(game, **options)
    target = (position[1] * 40, position[0] * 40)
    target_events = [event for event in events if event[1] == target]
    assert [event[0] for event in target_events] == ['mine', 'flag']
    assert before['opened_surfaces'][position[0]][position[1]]
    events.clear()
    palette = BoardPalette(covered='#ffffff', revealed='#000000', flag_fill='#444444',
                           flag_ink='#666666', mine_body='#ffffff')
    colored, after = renderer.render_board(game, palette_override=palette, **options)
    target_events = [event for event in events if event[1] == target]
    assert [event[0] for event in target_events] == ['mine', 'flag']
    assert target_events[0][2]['body'] == '#ffffff'
    assert target_events[1][2]['fill'] == '#444444'
    assert target_events[1][2]['ink'] == '#666666'
    assert image.size == colored.size
    for key in ('boxes', 'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert before[key] == after[key]
    assert np.array_equal(get_visible_cells(game), visible)
    active = deepcopy(game)
    active['status'] = 'active'
    events.clear()
    _, active_metadata = renderer.render_board(active, **options)
    assert [event[0] for event in events if event[1] == target] == ['flag']
    assert not active_metadata['opened_surfaces'][position[0]][position[1]]
    ordinary_mine = deepcopy(game)
    ordinary_mine['flags'][position] = False
    events.clear()
    _, mine_metadata = renderer.render_board(ordinary_mine, **options)
    assert [event[0] for event in events if event[1] == target] == ['mine']
    assert mine_metadata['opened_surfaces'][position[0]][position[1]]
