"""Native board font defaults, strict local faces, and split-independent preparation."""
import random

import pytest

from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.minesweeper.defaults import NATIVE_FONT_DEFAULTS
from synthetic_scenes.minesweeper.native_fonts import resolve_native_font
from synthetic_scenes.sampling.minesweeper import appearance_sampling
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
def test_native_defaults_match_schema_and_shared_inventory(style):
    family, bold = EXPECTED[style]
    assert NATIVE_FONT_DEFAULTS[style] == {'font_family': family, 'bold': bold, 'font_scale': .72}
    assert family in FONT_FAMILIES['shared']['sans_serif']
    appearance = GameAppearance(style=style)
    assert (appearance.font_family, appearance.bold, appearance.font_scale) == (family, bold, .72)
    assert (appearance.font_sx, appearance.font_sy, appearance.font_dx, appearance.font_dy) == (1., 1., 0., 0.)


@pytest.mark.parametrize('style', EXPECTED)
def test_explicit_fields_override_native_defaults(style):
    appearance = GameAppearance(style=style, font_family='Cousine', bold=False, font_scale=.8)
    assert (appearance.font_family, appearance.bold, appearance.font_scale) == ('Cousine', False, .8)
    assert resolve_native_font(style, font_family='Cousine')['bold'] == EXPECTED[style][1]


@pytest.mark.parametrize('split', ['train', 'val', 'test'])
def test_native_faces_are_prepared_across_splits(split, monkeypatch, tmp_path):
    monkeypatch.setattr(appearance_sampling.google_fonts, 'download', lambda: None)
    monkeypatch.setattr(appearance_sampling, '_family_weights', lambda family: (False, True))
    monkeypatch.setattr(appearance_sampling, 'local_font_path', lambda family: tmp_path)
    policy = appearance_sampling.resolve_appearance_policy({'custom_probability': 0.})
    prepared = appearance_sampling.prepare_fonts(policy, [split])
    assert set(prepared['supported_bold']) == {family for family, _ in EXPECTED.values()}
    for style, (family, bold) in EXPECTED.items():
        single = appearance_sampling.resolve_appearance_policy({
            'custom_probability': 0., 'board_style_weights': {style: 1},
        })
        result = appearance_sampling.sample_appearance(
            random.Random(4), single, split=split, cell_size=32, faces=prepared['supported_bold'],
        )
        assert result['style'] == style
        assert GameAppearance.model_validate(result).font_family == family
        assert GameAppearance.model_validate(result).bold is bold


def test_missing_native_files_raise_without_system_matching(monkeypatch, tmp_path):
    from synthetic_scenes.minesweeper import fonts
    monkeypatch.setattr(fonts, 'local_font_path', lambda family: tmp_path / 'missing')
    fonts._local_faces.cache_clear()
    with pytest.raises(FileNotFoundError, match='No upright font files'):
        fonts.local_typeface_for('Arimo', True)
    fonts._local_faces.cache_clear()


@pytest.mark.parametrize('style', EXPECTED)
def test_direct_board_metadata_resolves_native_font(style, monkeypatch):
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
def prepared_native_fonts():
    from synthetic_scenes.assets.fonts.google import download
    download()


@pytest.mark.parametrize('style', EXPECTED)
def test_native_local_face_has_requested_weight(style, prepared_native_fonts):
    from synthetic_scenes.minesweeper.fonts import local_typeface_for, resolved_weight
    family, bold = EXPECTED[style]
    face = local_typeface_for(family, bold)
    assert face is not None
    assert face.getFamilyName().casefold() == family.casefold()
    assert resolved_weight(face) == (700 if bold else 400)


def test_direct_board_explicit_font_overrides_native(monkeypatch):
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
