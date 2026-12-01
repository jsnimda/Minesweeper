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
