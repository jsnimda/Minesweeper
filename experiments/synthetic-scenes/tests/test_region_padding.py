"""Game-region outer padding validation, layout and scene forwarding."""
import copy

import pytest
from pydantic import ValidationError

from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid, region_layout
from synthetic_scenes.minesweeper.renderer import STYLES, render_board, render_game_region
from synthetic_scenes.render import PlacementError, render_scene
from synthetic_scenes.schema import GameAppearance


@pytest.mark.parametrize("value", [.5, .75, 1, 1.5, 2.0])
def test_valid_padding_scale(value):
    assert GameAppearance(region_padding_scale=value).model_dump()["region_padding_scale"] == value
    assert GameAppearance().region_padding_scale is None
    assert GameAppearance(region_padding_scale=None).region_padding_scale is None


@pytest.mark.parametrize("value", [.49, 2.01, float("inf"), float("nan"), True, "1", 10**500])
def test_invalid_padding_scale(value):
    with pytest.raises(ValidationError):
        GameAppearance(region_padding_scale=value)
    with pytest.raises(ValueError):
        measure_game_region(3, 3, region_padding_scale=value)
    with pytest.raises(ValueError):
        render_game_region(generate_game(seed=42), region_padding_scale=value)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_defaults_and_board_independence(style):
    game = generate_game(rows=3, columns=3, mine_count=1, status="new", seed=42)
    base, meta = render_game_region(game, style=style, cell_size=24)
    default, default_meta = render_game_region(game, style=style, cell_size=24, region_padding_scale=None)
    assert base.tobytes() == default.tobytes() and meta == default_meta
    if style not in ("google", "flat"):
        nominal, nominal_meta = render_game_region(game, style=style, cell_size=24, region_padding_scale=1.0)
        assert base.tobytes() == nominal.tobytes() and meta == nominal_meta
    grid, grid_meta = render_board(game, style=style, cell_size=24)
    other, other_meta = render_board(game, style=style, cell_size=24, region_padding_scale=2.0)
    assert grid.tobytes() == other.tobytes() and grid_meta == other_meta


@pytest.mark.parametrize("style,nominal", [("classic", 6), ("windows7", 16),
                                            ("microsoft", 16), ("rounded", 12)])
@pytest.mark.parametrize("scale,zoom", [(0.5, 1.0), (1.0, 1.0), (2.0, 1.0), (.75, 1.25)])
def test_layout_padding_and_measurement(style, nominal, scale, zoom, request):
    if style != "classic":
        request.getfixturevalue("prepared_fonts")
    size = max(8, round(24 * zoom))
    grid = measure_grid(9, 9, style, 24, zoom)
    layout = region_layout(grid, style, size, zoom, region_padding_scale=scale)
    pad = max(1, round(nominal * scale * zoom))
    assert layout["size"] == measure_game_region(9, 9, style, 24, zoom, region_padding_scale=scale)
    if style == "classic":
        assert layout["header_box"][0] == layout["edge"] + pad
        assert layout["header_box"][1] == layout["edge"] + pad
        assert layout["grid_frame_thickness"] == 4.5 * zoom
    elif style == "windows7":
        frame = max(1, round(3 * zoom))
        assert layout["pad"] == pad
        assert layout["grid_origin"][1] == pad + frame
        assert layout["size"][1] - layout["timer"][3] == max(1, round(8 * scale * zoom))
    elif style == "microsoft":
        assert layout["grid_origin"][0] == pad
        assert layout["board_width"] == grid[0] + 2 * pad
    else:
        assert layout["padding"] == pad
        assert layout["size"][1] - layout["grid_origin"][1] - grid[1] == pad


@pytest.mark.parametrize("style", ["google", "flat"])
@pytest.mark.parametrize("scale", [.5, 1., 2.])
@pytest.mark.parametrize("zoom", [.2, 1., 1.25, 2.])
@pytest.mark.parametrize("columns", [2, 20])
@pytest.mark.parametrize("background", [None, "#8098af"])
@pytest.mark.usefixtures("prepared_fonts")
def test_exterior_padding_translates_unchanged_content(style, scale, zoom, columns, background):
    from synthetic_scenes.minesweeper.defaults import REGION_BACKGROUND_DEFAULTS

    game = generate_game(rows=2, columns=columns, mine_count=1, status="new", seed=42)
    options = dict(style=style, cell_size=16, zoom=zoom, region_background=background, cell_details=True)
    base, original = render_game_region(game, **options)
    padded, translated = render_game_region(game, region_padding_scale=scale, **options)
    pad = max(1, round(12 * scale * max(.25, zoom)))
    assert padded.size == (base.width + 2 * pad, base.height + 2 * pad)
    assert padded.size == measure_game_region(2, columns, style, 16, zoom, remaining=1,
                                               region_padding_scale=scale)
    assert padded.crop((pad, pad, pad + base.width, pad + base.height)).tobytes() == base.tobytes()
    assert translated["grid_origin"] == tuple(v + pad for v in original["grid_origin"])
    for axis in ("x_edges", "y_edges"):
        assert translated[axis] == [value + pad for value in original[axis]]
        assert all(type(a) is type(b) for a, b in zip(original[axis], translated[axis]))
    assert translated["boxes"]["game_region"] == (0, 0, *padded.size)
    for name in ("game_content", "grid", "mine_counter", "timer"):
        assert translated["boxes"][name] == tuple(v + pad for v in original["boxes"][name])
    for row, new_row in zip(original["cell_boxes"], translated["cell_boxes"]):
        for old, new in zip(row, new_row):
            assert new == tuple(v + pad for v in old)
    expected = background or REGION_BACKGROUND_DEFAULTS[style]
    rgb = tuple(bytes.fromhex(expected.lstrip("#")))
    for bounds in ((0, 0, padded.width, pad), (0, padded.height - pad, padded.width, padded.height),
                   (0, pad, pad, padded.height - pad),
                   (padded.width - pad, pad, padded.width, padded.height - pad)):
        assert padded.crop(bounds).getcolors() == [(padded.crop(bounds).width * padded.crop(bounds).height, rgb)]


@pytest.mark.parametrize("style", ["google", "flat"])
@pytest.mark.usefixtures("prepared_fonts")
def test_padding_preserves_wide_controls_and_alignment(style):
    options = dict(remaining=-1234567, elapsed=1234567)
    base = region_layout((16, 32), style, 16, 1.25, **options)
    padded = region_layout((16, 32), style, 16, 1.25, region_padding_scale=2., **options)
    pad = round(12 * 2 * 1.25)
    assert base["minimum_width"] > 16
    assert padded["size"] == tuple(v + 2 * pad for v in base["size"])
    for key in ("mine_counter", "timer", "grid_origin"):
        assert padded[key] == tuple(v + pad for v in base[key])
    for key in ("header", "minimum_width", "icon_size", "icon_gap"):
        assert padded[key] == base[key]


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_geometry_and_custom_background(style):
    game = generate_game(rows=4, columns=5, mine_count=2, status="new", seed=42)
    options = dict(style=style, cell_size=24, zoom=1.25,
                   palette_override={"covered": "#526678", "revealed": "#bdc8d1"})
    first, meta = render_game_region(game, region_padding_scale=.5, region_background="#8098af", **options)
    second, other = render_game_region(game, region_padding_scale=2., region_background="#8098af", **options)
    assert first.size == measure_game_region(4, 5, style, 24, 1.25, remaining=2, region_padding_scale=.5)
    assert second.size == measure_game_region(4, 5, style, 24, 1.25, remaining=2, region_padding_scale=2.)
    assert meta["style_parameters"] == other["style_parameters"]
    assert meta["cell_states"] == other["cell_states"]
    for boxes, data in ((meta["cell_boxes"], meta), (other["cell_boxes"], other)):
        gx, gy = data["grid_origin"]
        assert tuple(value - (gx if index % 2 == 0 else gy)
                     for index, value in enumerate(boxes[0][0])) == (0, 0, 30, 30)
    if style == "rounded":
        assert first.getpixel((0, 0)) == second.getpixel((0, 0)) == (128, 152, 175)


@pytest.mark.usefixtures("prepared_fonts")
def test_microsoft_fixed_sidebar_and_height():
    for grid in ((80, 80), (80, 400)):
        small = region_layout(grid, "microsoft", 24, region_padding_scale=.5)
        large = region_layout(grid, "microsoft", 24, region_padding_scale=2.)
        assert small["sidebar_width"] == large["sidebar_width"]
        for key in ("mine_counter", "timer"):
            a, b = small[key], large[key]
            assert (a[2] - a[0], a[3] - a[1], a[1]) == (b[2] - b[0], b[3] - b[1], b[1])
            assert b[0] - a[0] == large["board_width"] - small["board_width"]
        assert small["size"][1] == max(grid[1] + 16, 90)
        assert large["size"][1] == max(grid[1] + 64, 90)


@pytest.mark.parametrize("style", STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_narrow_board_control_capacity(style):
    layout = region_layout((24, 24), style, 8, remaining=-1234567, elapsed=1234567,
                           region_padding_scale=2.)
    left, right = layout["mine_counter"], layout["timer"]
    assert all(0 <= b[0] < b[2] <= layout["size"][0] and 0 <= b[1] < b[3] <= layout["size"][1]
               for b in (left, right))
    if style != "microsoft":
        assert left[2] <= right[0] or right[2] <= left[0]


@pytest.mark.parametrize("mode", ["grid", "game", "desktop"])
@pytest.mark.parametrize("style", ["classic", "microsoft", "google", "flat", "rounded"])
@pytest.mark.usefixtures("prepared_fonts")
def test_scene_forwarding_and_desktop_fitting(mode, style):
    request = {"mode": mode, "seed": 7, "windows": [{"type": "minesweeper", "content": {
        "rows": 4, "columns": 5, "mine_count": 1, "status": "new", "progress": 0., "seed": 4,
        "appearance": {"style": style, "cell_size": 24, "zoom": 1.25, "region_padding_scale": 1.5}}}]}
    if mode == "desktop":
        request.update(screen={"width": 500, "height": 400, "scale": 1.25},
                       desktop={"shell": "taskbar", "style": "modern", "color_scheme": "light"},
                       wallpaper={"category": "procedural", "seed": 2})
    image, resolved, annotations = render_scene(request, details=("scene", "cell"))
    board = annotations["boards"][0]
    if mode == "grid":
        changed = copy.deepcopy(request)
        changed["windows"][0]["content"]["appearance"]["region_padding_scale"] = .5
        other, _, other_meta = render_scene(changed, details=("scene", "cell"))
        assert image.tobytes() == other.tobytes() and annotations == other_meta
    else:
        zoom = 1.25 * (1.25 if mode == "desktop" else 1.)
        expected = measure_game_region(4, 5, style, board["resolved_cell_size"], zoom,
                                       remaining=1, region_padding_scale=1.5)
        if mode == "game":
            assert image.size == expected
        else:
            from synthetic_scenes.desktop_rendering.generic_window import window_size
            x, y, right, bottom = board["window_box"]
            assert (right - x, bottom - y) == window_size(expected, style="modern", scale=1.25)
        parts = [board["boxes"][name] for name in ("grid", "mine_counter", "timer")]
        if style != "classic":
            assert board["boxes"]["game_content"] == tuple(
                (min if i < 2 else max)(box[i] for box in parts) for i in range(4))
        assert board["cell_boxes"][0][0][:2] == board["grid_origin"]
        assert resolved["layout"]


@pytest.mark.parametrize("style", ["microsoft", "rounded"])
@pytest.mark.parametrize("scale", [.5, 2.0])
@pytest.mark.usefixtures("prepared_fonts")
def test_padding_preserves_inherited_gap_background(style, scale):
    import skia
    from synthetic_scenes.image_conversion import image_to_pillow
    from synthetic_scenes.minesweeper.regions.microsoft import _draw_ambient

    game = generate_game(rows=3, columns=3, mine_count=0, status="new", seed=42)
    options = {"style": style, "cell_size": 32, "region_padding_scale": scale,
               "region_background": "#8098af",
               "palette_override": {"covered": "#526678", "revealed": "#bdc8d1"}}
    options["microsoft_gap_ratio" if style == "microsoft" else "rounded_gap_ratio"] = .5
    image, meta = render_game_region(game, **options)
    x, y, right, bottom = meta["boxes"]["grid"]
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
    different, other = render_game_region(game, **{**options, "region_background": "#b9a589"})
    assert meta == other and image.size == different.size


@pytest.mark.usefixtures("prepared_fonts")
def test_desktop_fitting_uses_custom_padding():
    from synthetic_scenes.desktop_rendering.generic_window import window_geometry
    from synthetic_scenes.desktop_rendering.screenshot import _work_area

    request = {"mode": "desktop", "seed": 7,
               "screen": {"width": 400, "height": 320, "scale": 1.25},
               "desktop": {"shell": "taskbar", "style": "modern", "color_scheme": "light"},
               "wallpaper": {"category": "procedural", "seed": 2},
               "windows": [{"type": "minesweeper", "content": {
                   "rows": 4, "columns": 5, "mine_count": 1, "status": "new", "progress": 0.,
                   "seed": 4, "appearance": {"style": "rounded", "cell_size": 64, "zoom": 1.25,
                                                "region_padding_scale": 2.0}}}]}
    desktop = request["desktop"]
    zoom = 1.25 * 1.25
    assert _work_area((400, 320), desktop, 1.25) == (0, 0, 400, 260)
    minimum = measure_game_region(4, 5, "rounded", 12, zoom, remaining=1,
                                  region_padding_scale=2.0)
    minimum_window, _ = window_geometry(minimum, style="modern", scale=1.25)
    assert minimum[1] == 224 and minimum_window[1] == 276
    with pytest.raises(PlacementError):
        render_scene(request, details=("scene", "cell"))

    # The same window can fit after the work area grows by 32 physical pixels.
    request["screen"]["height"] = 352
    work_area = _work_area((400, 352), desktop, 1.25)
    assert work_area == (0, 0, 400, 292)
    _, resolved, annotations = render_scene(request, details=("scene", "cell"))
    board = annotations["boards"][0]
    cell = board["resolved_cell_size"]
    assert 12 <= cell < 64
    assert resolved["windows"][0]["content"]["appearance"]["region_padding_scale"] == 2.0
    expected = measure_game_region(4, 5, "rounded", cell, zoom, remaining=1,
                                   region_padding_scale=2.0)
    default = measure_game_region(4, 5, "rounded", cell, zoom, remaining=1)
    assert expected[0] == default[0] + 38
    assert expected[1] == default[1] + 38
    window_size, offset = window_geometry(expected, style="modern", scale=1.25)
    x, y, right, bottom = board["window_box"]
    assert (right - x, bottom - y) == window_size
    assert work_area[0] <= x < right <= work_area[2]
    assert work_area[1] <= y < bottom <= work_area[3]
    assert board["boxes"]["game_content"] == tuple((min if i < 2 else max)(board["boxes"][name][i] for name in ("grid", "mine_counter", "timer")) for i in range(4))
    assert resolved["layout"][0]["box"] == board["window_box"]

    grid_size = measure_grid(4, 5, "rounded", cell, zoom)
    physical_cell = board["style_parameters"]["cell_size"]
    local = region_layout(grid_size, "rounded", physical_cell, zoom,
                          tile_gap=board["style_parameters"]["gap"], remaining=1,
                          region_padding_scale=2.0)
    region_x, region_y = x + offset[0], y + offset[1]
    for name in ("mine_counter", "timer"):
        assert board["boxes"][name] == tuple(
            coordinate + (region_x if index % 2 == 0 else region_y)
            for index, coordinate in enumerate(local[name])
        )
    gx, gy = local["grid_origin"]
    assert board["grid_origin"] == (region_x + gx, region_y + gy)
    assert board["cell_boxes"][0][0] == (
        region_x + gx, region_y + gy,
        region_x + gx + physical_cell, region_y + gy + physical_cell,
    )


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('override', [{}, {'region_padding_scale': None}, {'region_padding_scale': 1.25}])
@pytest.mark.usefixtures('prepared_fonts')
def test_serialized_appearance_preserves_padding_measurement(style, override):
    appearance = GameAppearance(style=style, cell_size=24, **override)
    serialized = appearance.model_dump_json(exclude_unset=True)
    restored = GameAppearance.model_validate_json(serialized).model_dump(exclude_unset=True)
    assert ('region_padding_scale' in restored) == bool(override)
    game = generate_game(rows=3, columns=4, mine_count=1, status='new', seed=42)
    image, _ = render_game_region(game, **restored)
    assert image.size == measure_game_region(3, 4, style, 24, remaining=1,
                                              region_padding_scale=restored.get('region_padding_scale'))


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('scale', [None, .5, 2.])
@pytest.mark.parametrize('zoom', [.75, 1.5])
@pytest.mark.parametrize('columns', [2, 20])
@pytest.mark.usefixtures('prepared_fonts')
def test_region_annotation_uses_recognizable_components(style, scale, zoom, columns):
    game = generate_game(rows=3, columns=columns, mine_count=1, status='new', seed=42)
    image, metadata = render_game_region(game, style=style, cell_size=16, zoom=zoom,
                                          region_padding_scale=scale)
    assert image.size == measure_game_region(3, columns, style, 16, zoom, remaining=1,
                                              region_padding_scale=scale)
    boxes = metadata['boxes']
    components = [boxes[name] for name in ('grid', 'mine_counter', 'timer', 'reset_button') if name in boxes]
    expected = tuple((min if i < 2 else max)(box[i] for box in components) for i in range(4))
    assert boxes['game_region'] == (0, 0, *image.size)
    assert boxes['game_content'] == expected
    left, top, right, bottom = expected
    assert 0 <= left < right <= image.width and 0 <= top < bottom <= image.height
    assert all(left <= x and top <= y and r <= right and b <= bottom
               for x, y, r, b in components)


@pytest.mark.usefixtures('prepared_fonts')
def test_classic_padding_keeps_complete_structural_frame():
    game = generate_game(rows=3, columns=3, mine_count=1, status='new', seed=42)
    small, small_meta = render_game_region(game, style='classic', region_padding_scale=.5)
    large, large_meta = render_game_region(game, style='classic', region_padding_scale=2.)
    assert small.size != large.size
    assert small_meta['boxes']['game_region'] == (0, 0, *small.size)
    assert large_meta['boxes']['game_region'] == (0, 0, *large.size)
