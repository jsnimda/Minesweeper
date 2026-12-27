"""Board font defaults, strict local faces, and split-independent preparation."""

import pytest

from synthetic_scenes.sampling.constants.appearance.font import pool_families
from synthetic_scenes.minesweeper.defaults import FONT_DEFAULTS
from synthetic_scenes.minesweeper.font_defaults import resolve_font_defaults
from synthetic_scenes.schema import GameAppearance


EXPECTED = {
    'classic': ('Arimo', True),
    'windows7': ('Open Sans', False),
    'microsoft': ('Inter', True),
    'google': ('Roboto', True),
    'flat': ('Noto Sans', True),
    'rounded': ('Nunito', True),
}


@pytest.mark.parametrize('style', EXPECTED)

def test_style_defaults_match_schema_and_shared_inventory(style):
    family, bold = EXPECTED[style]
    assert FONT_DEFAULTS[style] == {'font_family': family, 'bold': bold, 'font_scale': .72}
    assert family in pool_families('shared', 'sans_serif')
    appearance = GameAppearance(style=style)
    assert (appearance.font_family, appearance.bold, appearance.font_scale) == (family, bold, .72)
    assert (appearance.font_sx, appearance.font_sy, appearance.font_dx, appearance.font_dy) == (1., 1., 0., 0.)


@pytest.mark.parametrize('style', EXPECTED)

def test_explicit_fields_override_style_defaults(style):
    appearance = GameAppearance(style=style, font_family='Cousine', bold=False, font_scale=.8)
    assert (appearance.font_family, appearance.bold, appearance.font_scale) == ('Cousine', False, .8)
    assert resolve_font_defaults(style, font_family='Cousine')['bold'] == EXPECTED[style][1]




def test_missing_default_files_raise_without_system_matching(monkeypatch, tmp_path):
    from synthetic_scenes.minesweeper import fonts
    monkeypatch.setattr(fonts, 'local_font_path', lambda family: tmp_path / 'missing')
    fonts._local_faces.cache_clear()
    with pytest.raises(FileNotFoundError, match='No upright font files'):
        fonts.local_typeface_for('Arimo', True)
    fonts._local_faces.cache_clear()


@pytest.mark.parametrize('style', EXPECTED)

def test_direct_board_metadata_resolves_default_font(style, monkeypatch):
    import numpy as np
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game

    monkeypatch.setattr(renderer, 'local_typeface_for', lambda *args: object())
    monkeypatch.setattr(renderer, 'font_for', lambda *args: object())
    game = generate_game(rows=1, columns=1, mine_count=0, status='new', seed=1)
    _, metadata = renderer.render_board(game, style=style, visible_cells=np.array([[CellState.HIDDEN]]))
    params = metadata['style_parameters']
    assert (params['font_family'], params['bold'], params['font_scale']) == (*EXPECTED[style], .72)


@pytest.fixture(scope='module')
def prepared_font_defaults():
    from synthetic_scenes.assets.fonts.google import download
    download()


@pytest.mark.parametrize('style', EXPECTED)

def test_default_local_face_has_requested_weight(style, prepared_font_defaults):
    from synthetic_scenes.minesweeper.fonts import local_typeface_for, resolved_weight
    family, bold = EXPECTED[style]
    face = local_typeface_for(family, bold)
    assert face is not None
    assert face.getFamilyName().casefold() == family.casefold()
    assert resolved_weight(face) == (700 if bold else 400)


def test_direct_board_explicit_font_overrides_default(monkeypatch):
    import numpy as np
    from synthetic_scenes.minesweeper import renderer
    from synthetic_scenes.minesweeper.board import CellState, generate_game

    calls = []
    monkeypatch.setattr(renderer, 'font_for', lambda *args: calls.append(args) or object())
    game = generate_game(rows=1, columns=1, mine_count=0, status='new', seed=1)
    _, metadata = renderer.render_board(
        game, style='windows7', font_family='Cousine', bold=True, font_scale=.8,
        visible_cells=np.array([[CellState.HIDDEN]]),
    )
    assert calls == [('Cousine', 32 * .8, True)]
    params = metadata['style_parameters']
    assert (params['font_family'], params['bold'], params['font_scale']) == ('Cousine', True, .8)


def test_local_bold_does_not_fall_back_to_regular(monkeypatch, tmp_path):
    from synthetic_scenes.minesweeper import fonts
    monkeypatch.setattr(fonts, 'local_font_path', lambda family: tmp_path)
    monkeypatch.setattr(fonts, '_local_weight', lambda directory, weight: None)
    fonts.typeface_for.cache_clear()
    with pytest.raises(ValueError, match='700'):
        fonts.typeface_for('Arimo', True)
    fonts.typeface_for.cache_clear()
