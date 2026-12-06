"""Basic color contrast and Windows 7 lighting checks."""

import pytest

from synthetic_scenes.color.hex import hex_contrast_ratio, hex_relative_luminance


def test_relative_luminance_and_contrast():
    assert hex_contrast_ratio('#000000', '#ffffff') == pytest.approx(21)
    assert hex_contrast_ratio('#aabbcc', '#aabbcc') == pytest.approx(1)
    assert hex_contrast_ratio('#ff0000', '#ffffff') == pytest.approx(4.0, abs=0.002)
    assert hex_contrast_ratio('#000000', '#808080') == pytest.approx(5.317, abs=0.002)
    for first, second in (('#ff0000', '#00ff00'), ('#000000', '#ffffff'), ('#123456', '#abcdef')):
        assert hex_contrast_ratio(first, second) == hex_contrast_ratio(second, first)
        assert 1 <= hex_contrast_ratio(first, second) <= 21


def test_windows7_adaptive_highlight():
    pytest.importorskip('skia')
    from synthetic_scenes.minesweeper.styles.windows7 import highlight_multiplier, revealed_gradient_colors

    bright, _ = revealed_gradient_colors('#505050', highlight_multiplier('#242424'))
    assert hex_relative_luminance(bright) < hex_relative_luminance(revealed_gradient_colors('#505050', 1.0)[0])
