"""Color mathematics and built-in renderer themes."""
import pytest

from synthetic_scenes.color.hex import hex_contrast_ratio, hex_relative_luminance, hex_to_rgb, mix_rgb
from synthetic_scenes.color.math import contrast_ratio, relative_luminance, srgb_to_linear


def test_color_math():
    assert srgb_to_linear((0.04045,))[0] == pytest.approx(0.04045 / 12.92)
    assert hex_relative_luminance('#000000') == 0
    assert hex_relative_luminance('#ffffff') == pytest.approx(1)
    assert hex_relative_luminance('#ff0000') == pytest.approx(0.2126)
    assert hex_relative_luminance('#808080') == pytest.approx(0.21586, abs=0.00001)
    assert hex_contrast_ratio('#000000', '#ffffff') == pytest.approx(21)
    assert hex_contrast_ratio('#ffffff', '#000000') == pytest.approx(21)
    assert hex_contrast_ratio('#123456', '#123456') == pytest.approx(1)
    with pytest.raises(ValueError):
        hex_relative_luminance('#xx0000')

@pytest.mark.parametrize('channel', [0.04044, 0.04045, 0.04046])
def test_srgb_transfer_boundary(channel):
    expected = channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
    assert srgb_to_linear((channel,))[0] == pytest.approx(expected)


@pytest.mark.parametrize('first,second', [('#000000', '#ffffff'), ('#12Ab56', '#abcdef'), ('#808080', '#ff0000')])
def test_hex_and_normalized_color_math_agree(first, second):
    first_rgb = tuple(int(first[i:i + 2], 16) / 255 for i in (1, 3, 5))
    second_rgb = tuple(int(second[i:i + 2], 16) / 255 for i in (1, 3, 5))
    assert hex_to_rgb(first) == first_rgb
    assert hex_relative_luminance(first) == relative_luminance(first_rgb)
    assert hex_contrast_ratio(first, second) == contrast_ratio(first_rgb, second_rgb)


@pytest.mark.parametrize('invalid', [None, 123, '', '#bad', '123456', '#1234567', '#xx0000', '#12345\n'])
def test_hex_color_validation(invalid):
    with pytest.raises(ValueError, match='color must be #RRGGBB'):
        hex_to_rgb(invalid)
    with pytest.raises(ValueError, match='color must be #RRGGBB'):
        hex_relative_luminance(invalid)
    with pytest.raises(ValueError, match='color must be #RRGGBB'):
        hex_contrast_ratio('#000000', invalid)


@pytest.mark.parametrize('style', ['classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded'])

@pytest.mark.usefixtures("prepared_fonts")

def test_none_palette_preserves_every_builtin_theme(style):
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.board import CellState, generate_game
    from synthetic_scenes.minesweeper.renderer import STYLES, render_board
    import numpy as np

    game = generate_game(rows=2, columns=4, mine_count=0, seed=42)
    cells = np.array([[CellState.HIDDEN, CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY],
                      [CellState.HIDDEN, CellState.REVEALED_EMPTY, CellState.REVEALED_EMPTY, CellState.HIDDEN]])
    for theme in STYLES[style].THEMES:
        baseline, baseline_metadata = render_board(game, style=style, theme=theme, visible_cells=cells)
        actual, actual_metadata = render_board(
            game, style=style, theme=theme, visible_cells=cells, palette_override=None,
        )
        assert actual.tobytes() == baseline.tobytes()
        assert actual_metadata == baseline_metadata
        assert 'palette_override' not in actual_metadata['style_parameters']

def test_rgb_mixing_and_endpoints():
    assert mix_rgb('#123456', '#abcdef', 0) == '#123456'
    assert mix_rgb('#123456', '#abcdef', 1) == '#abcdef'
    assert mix_rgb('#000000', '#ffffff', 0.5) == '#808080'
    assert mix_rgb('#010203', '#000000', 0.5) == '#000102'
    with pytest.raises(ValueError):
        mix_rgb('#000000', '#ffffff', 1.1)
    with pytest.raises(ValueError):
        mix_rgb('#bad', '#ffffff', 0.5)

def test_renderer_and_validated_mixing_share_encoded_rounding():
    from synthetic_scenes.minesweeper.drawing import mix

    for source, target, strength in (
        ("#010203", "#000000", .5),
        ("#123456", "#abcdef", .35),
        ("#000000", "#ffffff", 1.0),
    ):
        assert mix(source, target, strength) == mix_rgb(source, target, strength)
    # The drawing helper historically also accepts bare hex and extra channels.
    assert mix("01020304", "00000000", .5) == "#00010202"
    with pytest.raises(ValueError):
        mix_rgb("010203", "000000", .5)


@pytest.mark.parametrize("color", ["#202020", "#808080", "#eeeeee", "#ff0000", "#007fff", "#00ff40"])
@pytest.mark.parametrize("delta", [-.15, -.06, .12, .15])
def test_adjust_lightness_tracks_clamped_oklab_target(color, delta):
    from synthetic_scenes.color.hex import adjust_lightness
    from synthetic_scenes.color.math import srgb_to_oklab

    original = srgb_to_oklab(hex_to_rgb(color))[0]
    target = max(0., min(1., original + delta))
    result = adjust_lightness(color, delta)
    achieved = srgb_to_oklab(hex_to_rgb(result))[0]
    assert achieved == pytest.approx(target, abs=.01)
    assert adjust_lightness(color, delta) == result
    endpoint = "#ffffff" if delta > 0 else "#000000"
    for step in range(1001):
        candidate = mix_rgb(color, endpoint, step / 1000)
        candidate_lightness = srgb_to_oklab(hex_to_rgb(candidate))[0]
        assert abs(achieved - target) <= abs(candidate_lightness - target) + 1e-12


def test_adjust_lightness_endpoints_and_validation():
    from synthetic_scenes.color.hex import adjust_lightness

    assert adjust_lightness("#ABCDEF", 0) == "#ABCDEF"
    assert adjust_lightness("#000000", -.5) == "#000000"
    assert adjust_lightness("#ffffff", .5) == "#ffffff"
    assert adjust_lightness("#808080", 2.) == "#ffffff"
    assert adjust_lightness("#808080", -2.) == "#000000"
    assert adjust_lightness("#000000", 1.) == "#ffffff"
    assert adjust_lightness("#ffffff", -1.) == "#000000"
    for invalid in ("red", "#123", "#12345678", None):
        with pytest.raises(ValueError):
            adjust_lightness(invalid, 0.)
    for delta in (float("nan"), float("inf"), -float("inf")):
        with pytest.raises(ValueError):
            adjust_lightness("#808080", delta)
