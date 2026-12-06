"""Regression coverage for explicit game-region background colors."""
import copy

import pytest
from pydantic import ValidationError

from synthetic_scenes.color.hex import adjust_lightness, hex_to_rgb
from synthetic_scenes.color.math import srgb_to_oklab
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.regions.backgrounds import resolve_background
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.render import render_scene
from synthetic_scenes.schema import GameAppearance


def test_configuration_and_derivation():
    assert GameAppearance().region_background is None
    assert GameAppearance(region_background="#8098AF").model_dump()["region_background"] == "#8098af"
    for invalid in ("red", "#123", "#12345678", 123):
        with pytest.raises(ValidationError):
            GameAppearance(region_background=invalid)
    classic = resolve_background("classic", "#8098af")
    assert classic == {
        "surface": "#8098af", "header": "#7d94ab",
        "highlight": adjust_lightness("#8098af", .12),
        "shadow": adjust_lightness("#8098af", -.12),
    }
    initial = srgb_to_oklab(hex_to_rgb(classic["surface"]))[0]
    assert srgb_to_oklab(hex_to_rgb(classic["highlight"]))[0] == pytest.approx(initial + .12, abs=.01)
    assert srgb_to_oklab(hex_to_rgb(classic["shadow"]))[0] == pytest.approx(initial - .12, abs=.01)
    assert resolve_background("windows7", "#8098af") == {
        "top": "#acbccb", "middle": "#8098af", "bottom": "#667a8c", "lighting": "#465460",
        "frame_outer": "#99adbf", "frame_middle": "#536372", "frame_inner": "#2d353d"}
    assert resolve_background("microsoft", "#8098af") == {"center": "#8fa4b9", "edge": "#536372"}
    for style in ("google", "flat", "rounded"):
        assert resolve_background(style, "#8098af") == {"surface": "#8098af"}


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_region_preserves_geometry_and_board(style):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    options = {"style": style, "cell_size": 24, "zoom": 1.25}
    baseline, meta = render_game_region(game, **options)
    explicit_none, none_meta = render_game_region(game, region_background=None, **options)
    custom, custom_meta = render_game_region(game, region_background="#8098af", **options)
    assert baseline.tobytes() == explicit_none.tobytes()
    assert meta == none_meta == custom_meta
    assert baseline.size == custom.size
    if style not in ("microsoft", "rounded"):
        assert baseline.crop(meta["boxes"]["grid"]).tobytes() == custom.crop(meta["boxes"]["grid"]).tobytes()
    else:
        x, y = meta["grid_origin"]
        center = meta["style_parameters"]["cell_size"] // 2
        assert baseline.getpixel((x + center, y + center)) == custom.getpixel((x + center, y + center))
    board, board_meta = render_board(game, **options)
    ignored, ignored_meta = render_board(game, region_background="#8098af", **options)
    assert board.tobytes() == ignored.tobytes()
    assert board_meta == ignored_meta
    with pytest.raises(ValidationError):
        render_game_region(game, region_background="invalid", **options)


@pytest.mark.parametrize("style", ["google", "flat", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_solid_background_and_narrow_board_fill(style):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    image, meta = render_game_region(game, style=style, cell_size=8, region_background="#8098af")
    assert image.getpixel((0, 0))[:3] == (128, 152, 175)
    if style != "rounded":
        assert image.getpixel((0, meta["boxes"]["grid"][1] + 1))[:3] == (128, 152, 175)


@pytest.mark.parametrize("mode", ["grid", "game", "desktop"])
@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_and_geometry(mode):
    request = {"mode": mode, "seed": 7, "windows": [{"type": "minesweeper", "content": {
        "rows": 4, "columns": 5, "mine_count": 1, "status": "new", "progress": 0.,
        "seed": 4, "appearance": {"style": "google", "cell_size": 24, "zoom": 1.25}}}]}
    if mode == "desktop":
        request.update(screen={"width": 400, "height": 320, "scale": 1.25},
                       desktop={"shell": "taskbar", "style": "modern", "color_scheme": "light"},
                       wallpaper={"category": "procedural", "seed": 2})
    changed = copy.deepcopy(request)
    changed["windows"][0]["content"]["appearance"]["region_background"] = "#8098af"
    image, _, meta = render_scene(request, details=("scene", "cell"))
    custom, _, custom_meta = render_scene(changed, details=("scene", "cell"))
    assert meta == custom_meta
    assert (image.tobytes() == custom.tobytes()) == (mode == "grid")


@pytest.mark.parametrize("background", ["#8098af", "#b9a589"])
@pytest.mark.usefixtures("prepared_fonts")
def test_flat_cutout_and_rounded_pills(background):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    # At 5x zoom the icon is 120 pixels wide, so the normalized cutout
    # center has a seven-pixel radius and its interior is unambiguous.
    flat, metadata = render_game_region(
        game, style="flat", cell_size=24, zoom=5.0, region_background=background,
    )
    x, y, _, bottom = metadata["boxes"]["mine_counter"]
    icon_size = bottom - y
    cutout_center = (x + int(icon_size * 48 / 120), y + int(icon_size * 48 / 120))
    mine_center = (x + icon_size // 2, y + icon_size // 2)
    assert flat.getpixel(cutout_center)[:3] == tuple(bytes.fromhex(background[1:]))
    assert flat.getpixel(mine_center)[:3] == (0, 0, 0)

    rounded, metadata = render_game_region(game, style="rounded", cell_size=24, region_background=background)
    x, y, right, bottom = metadata["boxes"]["mine_counter"]
    assert rounded.getpixel(((x + right) // 2, y + 2))[:3] == (255, 255, 255)


@pytest.mark.usefixtures("prepared_fonts")
def test_microsoft_sidebar_and_board_palette_independence():
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    palette = {"covered": "#36485B", "revealed": "#7C8A94"}
    baseline, metadata = render_game_region(game, style="microsoft", cell_size=24, palette_override=palette)
    custom, changed = render_game_region(game, style="microsoft", cell_size=24,
                                         palette_override=palette, region_background="#8098af")
    assert metadata == changed
    grid = metadata["boxes"]["grid"]
    center = metadata["style_parameters"]["cell_size"] // 2
    assert baseline.getpixel((grid[0] + center, grid[1] + center)) == custom.getpixel(
        (grid[0] + center, grid[1] + center)
    )
    sidebar = (grid[2] + 16, 0, baseline.width, baseline.height)
    assert baseline.crop(sidebar).tobytes() == custom.crop(sidebar).tobytes()
