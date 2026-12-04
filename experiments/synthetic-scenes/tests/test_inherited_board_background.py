"""Integrated boards reveal their surrounding region through tile gaps."""
import numpy as np
import pytest
import skia

from synthetic_scenes.image_conversion import image_to_pillow
from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.geometry import region_layout
from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient
from synthetic_scenes.minesweeper.renderer import render_board, render_game_region


@pytest.mark.parametrize("background", [None, "#8098af"])
@pytest.mark.parametrize("palette", [None, {"covered": "#506070", "revealed": "#c0c8d0"}])
@pytest.mark.usefixtures("prepared_fonts")
def test_microsoft_gaps_follow_region_space_gradient(background, palette):
    game = generate_game(rows=3, columns=4, mine_count=0, status="new", seed=42)
    options = dict(style="microsoft", cell_size=32, microsoft_gap_ratio=.5,
                   region_background=background, palette_override=palette)
    image, metadata = render_game_region(game, **options)
    grid_box = metadata["boxes"]["grid"]
    gx, gy, right, bottom = grid_box
    layout = region_layout((right - gx, bottom - gy), "microsoft", 32, 1.0, tile_gap=16)
    surface = skia.Surface(layout["board_width"], image.height)
    _draw_ambient(surface.getCanvas(), layout["board_width"], image.height, background)
    reference = image_to_pillow(surface.makeImageSnapshot())
    points = [(gx + 40, gy + 16), (gx + 136, gy + 112)]
    for point in points:
        assert image.getpixel(point) == reference.getpixel(point)
    assert reference.getpixel(points[0]) != reference.getpixel(points[1])
    assert image.getpixel((gx + 16, gy + 16)) != reference.getpixel((gx + 16, gy + 16))
    standalone, _ = render_board(game, **options)
    assert standalone.getpixel((40, 16)) != reference.getpixel(points[0])


@pytest.mark.parametrize("background,expected", [(None, (220, 226, 232)),
                                                  ("#8098af", (128, 152, 175))])
@pytest.mark.parametrize("palette", [None, {"covered": "#506070", "revealed": "#c0c8d0"}])
@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_gaps_corners_and_pills(background, expected, palette):
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    options = dict(style="rounded", cell_size=32, rounded_gap_ratio=.5,
                   rounded_radius_ratio=.5, palette_override=palette,
                   region_background=background)
    image, metadata = render_game_region(game, **options)
    x, y = metadata["grid_origin"]
    assert image.getpixel((x + 40, y + 16)) == expected
    assert image.getpixel((x, y)) == expected
    expected_cell = (143, 165, 186) if palette is None else (80, 96, 112)
    assert image.getpixel((x + 16, y + 16)) == expected_cell
    left, top, right, _ = metadata["boxes"]["mine_counter"]
    assert image.getpixel(((left + right) // 2, top + 2)) == (255, 255, 255)
    board, _ = render_board(game, **options)
    if palette is not None:
        assert board.getpixel((40, 16)) != expected


@pytest.mark.parametrize("style,options", [
    ("microsoft", {"microsoft_gap_ratio": .5, "microsoft_elevation": True,
                   "microsoft_elevation_ratio": .2}),
    ("rounded", {"rounded_gap_ratio": .5, "rounded_radius_ratio": .4}),
])
@pytest.mark.usefixtures("prepared_fonts")
def test_opaque_compositing_fractional_zoom_and_visible_content(style, options):
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    cells = np.array([[CellState.FLAG, CellState.HIDDEN],
                      [CellState.ONE, CellState.HIDDEN]])
    common = dict(style=style, cell_size=32, zoom=1.25, visible_cells=cells, **options)
    first, meta = render_game_region(game, native=True, region_background="#8098af", **common)
    second, other = render_game_region(game, native=True, region_background="#b9a589", **common)
    pixels = first.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType,
                           alphaType=skia.AlphaType.kUnpremul_AlphaType)
    assert np.all(pixels[:, :, 3] == 255)
    assert meta == other
    a = image_to_pillow(first)
    b = image_to_pillow(second)
    x, y = meta["grid_origin"]
    size = meta["style_parameters"]["cell_size"]
    pitch = meta["style_parameters"]["pitch"]
    # A hidden cell interior is unchanged, while its uncovered corner inherits the background.
    assert a.getpixel((x + pitch + size // 2, y + size // 2)) == b.getpixel(
        (x + pitch + size // 2, y + size // 2))
    assert a.getpixel((x + pitch, y)) != b.getpixel((x + pitch, y))
    # Flag content differs from a hidden cell interior with the same board palette.
    assert a.crop((x, y, x + size, y + size)).tobytes() != a.crop(
        (x + pitch, y, x + pitch + size, y + size)).tobytes()


@pytest.mark.usefixtures("prepared_fonts")
def test_rounded_antialias_and_background_color_is_not_a_color_key():
    game = generate_game(rows=2, columns=2, mine_count=0, status="new", seed=42)
    palette = {"covered": "#8098af", "revealed": "#d0d8e0"}
    options = dict(style="rounded", cell_size=32, rounded_gap_ratio=.5,
                   rounded_radius_ratio=.5, palette_override=palette)
    same, meta = render_game_region(game, region_background="#8098af", **options)
    different, other = render_game_region(game, region_background="#102030", **options)
    assert meta == other
    x, y = meta["grid_origin"]
    covered = (128, 152, 175)
    assert same.getpixel((x + 16, y + 16)) == covered
    assert different.getpixel((x + 16, y + 16)) == covered
    assert same.getpixel((x + 40, y + 16)) == covered
    assert different.getpixel((x + 40, y + 16)) == (16, 32, 48)
    # Antialiased corner pixels interpolate between the cell and the new background.
    corner = np.asarray(different)[y:y + 16, x:x + 16, :3]
    low = np.array((16, 32, 48))
    high = np.array(covered)
    assert np.any(np.all((corner > low) & (corner < high), axis=2))


@pytest.mark.parametrize("style", ["microsoft", "rounded"])
@pytest.mark.parametrize("mode", ["game", "desktop"])
@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_preserves_annotations(style, mode):
    import copy
    from synthetic_scenes.render import render_scene

    request = {"mode": mode, "seed": 7, "windows": [{"type": "minesweeper", "content": {
        "rows": 3, "columns": 3, "mine_count": 1, "status": "new", "progress": 0.,
        "seed": 4, "appearance": {"style": style, "cell_size": 24, "zoom": 1.25}}}]}
    if mode == "desktop":
        request.update(screen={"width": 500, "height": 400, "scale": 1.25},
                       desktop={"shell": "taskbar", "style": "modern", "color_scheme": "light"},
                       wallpaper={"category": "procedural", "seed": 2})
    changed = copy.deepcopy(request)
    changed["windows"][0]["content"]["appearance"]["region_background"] = "#8098af"
    image, resolved, annotations = render_scene(request, details=("scene", "cell"))
    custom, custom_resolved, custom_annotations = render_scene(changed, details=("scene", "cell"))
    assert annotations == custom_annotations
    assert resolved["layout"] == custom_resolved["layout"]
    assert image.size == custom.size
    assert image.tobytes() != custom.tobytes()
