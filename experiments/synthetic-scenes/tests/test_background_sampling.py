"""Background overrides, geometry and color mathematics."""
import pytest

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("style", STYLES)

@pytest.mark.usefixtures("prepared_fonts")

def test_background_color_rendering_and_geometry(style):
    custom = "#8098af"
    assert GameAppearance(style=style, region_background=custom).region_background == custom
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    options = {"style": style, "cell_size": 24}
    baseline, meta = render_game_region(game, **options)
    default, default_meta = render_game_region(game, region_background=None, **options)
    changed, changed_meta = render_game_region(game, region_background=custom, **options)
    assert baseline.tobytes() == default.tobytes()
    assert meta == default_meta == changed_meta
    assert baseline.size == changed.size
    board, board_meta = render_board(game, **options)
    unchanged, unchanged_meta = render_board(game, region_background=custom, **options)
    assert board.tobytes() == unchanged.tobytes() and board_meta == unchanged_meta

@pytest.mark.usefixtures("prepared_fonts")

def test_manual_override_is_not_limited():
    assert GameAppearance(style="google", region_background="#ffffff").region_background == "#ffffff"
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    image, _ = render_game_region(game, style="flat", region_background="#ffffff")
    assert image.getpixel((0, 0)) == (255, 255, 255)

@pytest.mark.parametrize("style", ["microsoft", "rounded"])

@pytest.mark.usefixtures("prepared_fonts")

def test_background_is_inherited_in_integrated_gaps(style):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.geometry import region_layout
    from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient

    background = "#8098af"
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    options = {"style": style, "cell_size": 32, "region_background": background}
    options["microsoft_gap_ratio" if style == "microsoft" else "rounded_gap_ratio"] = .5
    image, metadata = render_game_region(game, **options)
    x, y, right, bottom = metadata["boxes"]["grid"]
    point = (x + 40, y + 16)
    if style == "rounded":
        expected = (128, 152, 175)
    else:
        layout = region_layout((right - x, bottom - y), "microsoft", 32, 1.0, tile_gap=16)
        surface = skia.Surface(layout["board_width"], image.height)
        _draw_ambient(surface.getCanvas(), layout["board_width"], image.height, background)
        expected = image_to_pillow(surface.makeImageSnapshot()).getpixel(point)
    assert image.getpixel(point) == expected
