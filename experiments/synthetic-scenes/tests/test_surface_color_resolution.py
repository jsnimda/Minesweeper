"""Fixed auxiliary surface colors are internal to style resolution."""
from random import getstate

import pytest
from pydantic import ValidationError

from synthetic_scenes.minesweeper.palette import BoardPalette


REMOVED_FIELDS = ('covered_highlight', 'covered_dark', 'covered_light', 'revealed_dark', 'revealed_light',
                  'covered_rim', 'revealed_rim', 'flag_rim', 'flag_edge', 'covered_edge', 'revealed_edge',
                  'covered_alt', 'revealed_alt', 'boundary', 'gap_background', 'flag_surface')


def test_public_palette_has_only_primary_and_symbol_colors():
    assert set(BoardPalette.model_fields) == {
        'covered', 'revealed', 'starting_marker', 'question_mark', 'flag_fill', 'flag_ink', 'mine_body', 'exploded_fill', 'wrong_flag_cross',
    }
    for field in REMOVED_FIELDS:
        with pytest.raises(ValidationError):
            BoardPalette.model_validate({'covered': '#123456', 'revealed': '#abcdef', field: '#777777'})


@pytest.mark.parametrize('covered,revealed', [('#777777', '#eeeeee'), ('#244a70', '#dfb779'),
                                             ('#eeeeee', '#222222'), ('#222222', '#111111')])
def test_fixed_surface_formulas(covered, revealed):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.drawing import mix
    from synthetic_scenes.color.hex import adjust_lightness, hex_relative_luminance, hex_to_rgb
    from synthetic_scenes.color.math import srgb_to_oklab
    from synthetic_scenes.minesweeper.renderer import STYLES
    from synthetic_scenes.minesweeper.styles.microsoft import FLAG_TINT_COLOR

    palette = BoardPalette(covered=covered, revealed=revealed, flag_fill='#123456')
    state = getstate()
    resolved = {style: module.resolve_palette(palette) for style, module in STYLES.items()}
    assert getstate() == state
    assert resolved == {style: module.resolve_palette(palette) for style, module in STYLES.items()}
    classic = resolved['classic']
    assert classic['covered_face'] == covered
    assert classic['revealed_face'] == revealed
    for key, primary, delta in (
        ('covered_highlight', covered, .15),
        ('covered_edge', covered, -.15),
        ('revealed_edge', revealed, -.06),
    ):
        assert classic[key] == adjust_lightness(primary, delta)
        initial = srgb_to_oklab(hex_to_rgb(primary))[0]
        target = max(0., min(1., initial + delta))
        assert srgb_to_oklab(hex_to_rgb(classic[key]))[0] == pytest.approx(target, abs=.035)
    win = resolved['windows7']
    assert win['dark'] == mix(covered, '#000000', .24)
    assert win['light'] == mix(covered, '#ffffff', .16)
    assert win['opened_dark'] == mix(revealed, '#000000', .15)
    assert win['opened_light'] == mix(revealed, '#ffffff', .13)
    assert win['edge'] == mix(covered, '#000000', .40)
    assert win['opened_edge'] == mix(revealed, '#000000', .25)
    ms = resolved['microsoft']
    flag = mix(covered, FLAG_TINT_COLOR, .35)
    assert ms['flag_center'] == flag
    assert ms['covered_rim'] == mix(covered, '#000000', .22)
    assert ms['revealed_rim'] == mix(revealed, '#000000', .20)
    assert ms['flag_rim'] == mix(flag, '#000000', .22)
    assert ms['covered_outline'] == mix(covered, '#000000', .40)
    assert ms['revealed_outline'] == mix(revealed, '#000000', .35)
    assert ms['flag_outline'] == mix(flag, '#000000', .40)
    assert ms['gap_background'] == mix(mix(covered, revealed, .5), '#000000', .65)
    google = resolved['google']
    assert google['covered'] == [covered, mix(covered, '#000000', .08)]
    assert google['revealed'] == [revealed, mix(revealed, '#000000', .08)]
    assert google['boundary'] == mix(google['covered'][1], '#000000', .20)
    darker = min((covered, revealed), key=hex_relative_luminance)
    edge = mix(darker, '#000000', .25)
    assert resolved['flat']['covered_edge'] == resolved['flat']['revealed_edge'] == edge
    assert resolved['rounded']['gap_background'] == edge
    assert palette.flag_fill == '#123456'
