"""Symbol-only palettes preserve native surfaces and remain independently usable."""
from copy import deepcopy
import random

import numpy as np
import pytest
from pydantic import ValidationError

from synthetic_scenes.sampling.minesweeper import appearance_sampling as sampling
from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.palette import BoardPalette
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes.schema import GameAppearance


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def test_symbol_only_and_full_palette_round_trip():
    partial = BoardPalette.model_validate({'flag_ink': '#AABBCC', 'mine_body': '#123456'})
    assert not partial.has_surfaces and partial.symbol_overrides() == {'flag_ink': '#aabbcc', 'mine_body': '#123456'}
    assert BoardPalette.model_validate(partial.model_dump()) == partial
    appearance = GameAppearance(style='flat', palette_override={'question_mark': '#FF0000'})
    assert GameAppearance.model_validate(appearance.model_dump()) == appearance
    full = BoardPalette.model_validate({'covered': '#eeeeee', 'revealed': '#111111', 'flag_ink': '#aabbcc'})
    assert full.has_surfaces and full.model_dump(exclude_none=True)['covered'] == '#eeeeee'


@pytest.mark.parametrize('value', [
    {}, {'covered': '#ffffff'}, {'revealed': '#000000'},
    {'covered': None, 'revealed': '#ffffff'}, {'covered': '#ffffff', 'revealed': None},
    {'covered': None, 'revealed': None}, {'question_mark': None},
    {'flag_ink': '#zzz999'}, {'mine_body': True}, {'unsupported': '#000000'},
])
def test_partial_palette_rejects_invalid_or_incomplete_values(value):
    with pytest.raises(ValidationError):
        BoardPalette.model_validate(value)


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_symbol_only_palette_preserves_all_surface_pixels(style):
    game = generate_game(rows=2, columns=3, mine_count=0, status='new', seed=4)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.HIDDEN],
                      [CellState.REVEALED_EMPTY, CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    options = {'style': style, 'cell_size': 32, 'visible_cells': cells}
    before, before_meta = render_board(game, **options)
    after, after_meta = render_board(game, palette_override={'flag_ink': '#ff00ff', 'mine_body': '#00ffff'}, **options)
    assert before.tobytes() == after.tobytes()
    assert before_meta['boxes'] == after_meta['boxes'] and before_meta['cell_boxes'] == after_meta['cell_boxes']
    assert after_meta['style_parameters']['effective_palette']['surfaces'] is None


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_symbol_only_palette_preserves_game_region_pixels_without_symbols(style):
    game = generate_game(rows=2, columns=3, mine_count=0, status='new', seed=4)
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.HIDDEN],
                      [CellState.REVEALED_EMPTY, CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    options = {'style': style, 'cell_size': 32, 'visible_cells': cells}
    baseline, before = render_game_region(game, **options)
    changed, after = render_game_region(game, palette_override={'flag_ink': '#ff00ff'}, **options)
    assert baseline.tobytes() == changed.tobytes() and before['boxes'] == after['boxes']


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('state,override', [
    (CellState.FLAG, {'flag_fill': '#00ff00', 'flag_ink': '#ff00ff'}),
    (CellState.MINE, {'mine_body': '#00ffff'}),
    (CellState.QUESTION_MARK, {'question_mark': '#ff00ff'}),
    (CellState.EXPLODED_MINE, {'exploded_fill': '#00ffff'}),
    (CellState.WRONG_FLAG, {'wrong_flag_cross': '#00ffff'}),
])
@pytest.mark.usefixtures("prepared_fonts")
def test_symbol_only_palette_changes_symbols_without_geometry_changes(style, state, override):
    game = generate_game(rows=1, columns=1, mine_count=0, status='new', seed=4)
    cells = np.array([[state]])
    options = {'style': style, 'cell_size': 48, 'visible_cells': cells}
    baseline, original = render_board(game, **options)
    changed, metadata = render_board(game, palette_override=override, **options)
    assert baseline.size == changed.size and original['boxes'] == metadata['boxes']
    assert original['cell_boxes'] == metadata['cell_boxes']
    assert baseline.tobytes() != changed.tobytes()
    assert metadata['style_parameters']['palette_override'] == override


@pytest.mark.parametrize('style', STYLES)
def test_builtin_surfaces_generate_symbol_colors_using_effective_faces(style, monkeypatch):
    calls = {}
    monkeypatch.setattr(sampling, 'sample_flag_colors',
        lambda background, rng, **kwargs: calls.update(flag=(background, kwargs['design'])) or {'flag_ink': '#111111'})
    monkeypatch.setattr(sampling, 'sample_mine_color',
        lambda background, rng, **kwargs: calls.update(mine=background) or '#222222')
    monkeypatch.setattr(sampling, 'sample_exploded_fill',
        lambda body, rng, **kwargs: calls.update(explosion=body) or '#eeeeee')
    monkeypatch.setattr(sampling, 'sample_question_mark_color',
        lambda background, rng, **kwargs: calls.update(question=background) or '#333333')
    monkeypatch.setattr(sampling, 'sample_wrong_flag_cross', lambda *args, **kwargs: '#ff0000')
    monkeypatch.setattr(sampling, 'sample_digit_palette', lambda *args, **kwargs: ('#000000',) * 8)
    policy = sampling.resolve_appearance_policy({'board_color_mode_weights': {'default': 1}})
    appearance = {'style': style, 'theme': sampling.THEMES[style][0], 'flag_design': 'waving'}
    result = sampling._colors(random.Random(3), appearance, {}, policy)
    covered = sampling._builtin_covered(style, appearance['theme'])
    assert calls['flag'] == (sampling.flagged_surface_color(style, covered), 'waving')
    assert calls['mine'] == sampling._builtin_revealed(style, appearance['theme'])
    assert calls['question'] == covered and calls['explosion'] == '#222222'
    assert 'covered' not in result['palette_override'] and 'revealed' not in result['palette_override']
    assert result['palette_override']['flag_ink'] == '#111111'


def test_symbol_only_concrete_roles_override_sampling_and_feed_explosion(monkeypatch):
    calls = []
    monkeypatch.setattr(sampling, 'sample_mine_color', lambda *args, **kwargs: pytest.fail('mine resampled'))
    monkeypatch.setattr(sampling, 'sample_exploded_fill',
                        lambda body, rng, **kwargs: calls.append(body) or '#eeeeee')
    policy = sampling.resolve_appearance_policy({'overrides': {'palette_override': {'mine_body': '#123456'}}})
    overrides = deepcopy(policy['overrides'])
    result = sampling._colors(random.Random(7), {'style': 'flat', 'theme': 'default'}, overrides, policy)
    assert calls == ['#123456'] and result['palette_override']['mine_body'] == '#123456'
    assert 'covered' not in result['palette_override'] and overrides == policy['overrides']
