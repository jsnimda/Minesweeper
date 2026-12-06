"""Padding overrides preserve board geometry and inherited gaps."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style", ["classic", "windows7", "microsoft", "google", "flat", "rounded"])

@pytest.mark.usefixtures("prepared_fonts")

def test_padding_rendering_and_board_geometry(style):
    scale = 1.375
    assert GameAppearance(style=style, region_padding_scale=scale).region_padding_scale == scale
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    options = {"style": style, "cell_size": 24, "zoom": 1.25, "region_background": "#8098af"}
    image, meta = render_game_region(game, region_padding_scale=scale, **options)
    _, baseline = render_game_region(game, **options)
    assert image.size == measure_game_region(3, 3, style, 24, 1.25, remaining=1,
                                              region_padding_scale=scale)
    assert meta["style_parameters"] == baseline["style_parameters"]
    assert meta["cell_states"] == baseline["cell_states"]
    for metadata in (meta, baseline):
        x, y = metadata["grid_origin"]
        assert tuple(value - (x if i % 2 == 0 else y)
                     for i, value in enumerate(metadata["cell_boxes"][0][0])) == (0, 0, 30, 30)
    board, board_meta = render_board(game, **options)
    unchanged, other_meta = render_board(game, region_padding_scale=scale, **options)
    assert board.tobytes() == unchanged.tobytes() and board_meta == other_meta

@pytest.mark.parametrize("style", ["microsoft", "rounded"])

@pytest.mark.usefixtures("prepared_fonts")

def test_padding_preserves_inherited_gaps(style):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.geometry import region_layout
    from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient

    scale = 1.375
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    options = {"style": style, "cell_size": 32, "region_padding_scale": scale,
               "region_background": "#8098af"}
    options["microsoft_gap_ratio" if style == "microsoft" else "rounded_gap_ratio"] = .5
    image, metadata = render_game_region(game, **options)
    x, y, right, bottom = metadata["boxes"]["grid"]
    point = (x + 40, y + 16)
    if style == "rounded":
        expected = (128, 152, 175)
    else:
        layout = region_layout((right - x, bottom - y), style, 32, tile_gap=16,
                               region_padding_scale=scale)
        surface = skia.Surface(layout["board_width"], image.height)
        _draw_ambient(surface.getCanvas(), layout["board_width"], image.height, "#8098af")
        expected = image_to_pillow(surface.makeImageSnapshot()).getpixel(point)
    assert image.getpixel(point) == expected
