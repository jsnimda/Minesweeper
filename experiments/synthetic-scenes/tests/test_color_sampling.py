"""Color mathematics and built-in renderer themes."""
import pytest

from synthetic_scenes.minesweeper.colors import contrast_ratio, foreground_colors, linearize_srgb, mix_rgb, relative_luminance
from synthetic_scenes.minesweeper.color_palettes import DARK_COLORS, LIGHT_COLORS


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


def test_foreground_selection_uses_relative_luminance(monkeypatch):
    from synthetic_scenes.minesweeper import colors as color_sampling
    assert color_sampling.FOREGROUND_BACKGROUND_LUMINANCE_THRESHOLD == 0.25
    assert foreground_colors('#000000') is LIGHT_COLORS
    assert foreground_colors('#ffffff') is DARK_COLORS
    # Both colors have HLS lightness 0.5 but different relative luminance.
    assert foreground_colors('#0000ff') is LIGHT_COLORS
    assert foreground_colors('#00ff00') is DARK_COLORS
    with pytest.raises(ValueError):
        foreground_colors('#bad')
    for luminance, expected in ((0.249999, LIGHT_COLORS), (0.25, DARK_COLORS), (0.250001, DARK_COLORS)):
        monkeypatch.setattr(color_sampling, 'relative_luminance', lambda color: luminance)
        assert foreground_colors('#123456') is expected
