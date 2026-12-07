import numpy as np
import pytest
pytest.importorskip('skia')
from synthetic_scenes.minesweeper.board import generate_game
from synthetic_scenes.minesweeper.renderer import render_board, STYLES

@pytest.mark.parametrize('style',STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_render(style):
    image, meta = render_board(generate_game(status='active',progress=.4),style=style,cell_size=32)
    gap = {'classic': 0, 'windows7': 0, 'microsoft': 2, 'google': 0, 'flat': 0, 'rounded': 3}[style]
    expected = 9 * 32 + 8 * gap
    assert image.size==(expected,expected)
    assert meta['boxes']['grid']==(0,0,expected,expected)
    assert meta['cell_boxes'][0][0] == (0,0,32,32)
    assert meta['cell_boxes'][0][1][0] == 32 + gap
    assert meta['x_edges'][-1] == expected
    assert meta['renderer'].endswith('_hd')
    assert len(meta['x_edges'])==10


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('status', ['new', 'active', 'won', 'lost'])
@pytest.mark.usefixtures("prepared_fonts")
def test_game_region(style, status):
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(status=status, progress=.4, seed=42)
    grid, grid_meta = render_board(game, style=style)
    image, meta = render_game_region(game, style=style)
    gx, gy, right, bottom = meta['boxes']['grid']
    assert (right-gx, bottom-gy) == grid.size
    if style in ('microsoft', 'rounded'):
        assert image.crop((gx + 8, gy + 8, gx + 24, gy + 24)).tobytes() == grid.crop((8, 8, 24, 24)).tobytes()
    else:
        assert image.crop((gx, gy, right, bottom)).tobytes() == grid.tobytes()
    parts = [meta['boxes'][name] for name in ('grid', 'mine_counter', 'timer', 'reset_button') if name in meta['boxes']]
    assert meta['boxes']['game_region'] == (0, 0, *image.size)
    assert meta['boxes']['game_content'] == tuple(
        (min if i < 2 else max)(box[i] for box in parts) for i in range(4))
    left, top, panel_right, panel_bottom = meta['boxes']['game_region']
    content_left, content_top, content_right, content_bottom = meta['boxes']['game_content']
    assert left <= content_left and top <= content_top
    assert content_right <= panel_right and content_bottom <= panel_bottom
    assert meta['x_edges'] == [x+gx for x in grid_meta['x_edges']]
    assert meta['y_edges'] == [y+gy for y in grid_meta['y_edges']]
    assert meta['cell_boxes'][0][0] == (gx, gy, gx+32, gy+32)
    assert meta['cell_states'] == grid_meta['cell_states']
    assert ('reset_button' in meta['boxes']) == (style == 'classic')
    for name, (x,y,r,b) in meta['boxes'].items():
        assert 0 <= x < r <= image.width, name
        assert 0 <= y < b <= image.height, name
        if name in ('mine_counter', 'reset_button', 'timer'):
            assert r <= gx or x >= right or b <= gy or y >= bottom


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_game_region_cell_scale_and_narrow_layout(style):
    from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid, region_layout
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=2, columns=3, mine_count=0, status='new', seed=42)
    results = []
    for cell in (8, 32):
        grid_size = measure_grid(2, 3, style, cell)
        layout = region_layout(grid_size, style, cell)
        image, meta = render_game_region(game, style=style, cell_size=cell)
        assert image.size == measure_game_region(2, 3, style, cell) == layout['size']
        gx, gy = layout['grid_origin']
        if style == 'microsoft':
            assert gx == (layout['board_width']-grid_size[0])//2
        else:
            assert gx == (image.width-grid_size[0])//2
        assert meta['boxes']['grid'] == (gx, gy, gx+grid_size[0], gy+grid_size[1])
        assert meta['cell_boxes'][0][0] == (gx, gy, gx+cell, gy+cell)
        assert meta['x_edges'][0] == gx and meta['y_edges'][0] == gy
        controls = ['mine_counter', 'timer'] + (['reset_button'] if style == 'classic' else [])
        for name in controls:
            assert meta['boxes'][name] == layout[name]
        for index, name in enumerate(controls):
            x, y, r, b = meta['boxes'][name]
            assert 0 <= x < r <= image.width and 0 <= y < b <= image.height
            for other in controls[index+1:] + ['grid']:
                ox, oy, oright, obottom = meta['boxes'][other]
                assert r <= ox or oright <= x or b <= oy or obottom <= y
        results.append((grid_size, layout, controls))

    small, large = results
    assert small[0][0] < large[0][0] and small[0][1] < large[0][1]
    for name in small[2]:
        def dimensions(box):
            x, y, r, b = box
            return r-x, b-y
        assert dimensions(small[1][name]) == dimensions(large[1][name])
    # The vertical space outside the grid is fixed for each style.
    if style == 'microsoft':
        assert small[1]['size'][1] == max(small[0][1] + 32, 90)
        assert large[1]['size'][1] == max(large[0][1] + 32, 90)
    else:
        assert small[1]['size'][1]-small[0][1] == large[1]['size'][1]-large[0][1]


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures("prepared_fonts")
def test_counter_capacity_uses_actual_cell_pitch(style):
    from synthetic_scenes.minesweeper.geometry import measure_grid, region_layout

    layouts = [region_layout(measure_grid(2, 500, style, cell), style, cell)
               for cell in (8, 32, 64)]
    widths = [layout['mine_counter'][2]-layout['mine_counter'][0] for layout in layouts]
    assert widths[0] == widths[1] == widths[2]
    smaller = region_layout(measure_grid(2, 50, style, 32), style, 32)
    if style in ('google', 'flat', 'rounded'):
        assert widths[1] == smaller['mine_counter'][2]-smaller['mine_counter'][0]
        larger = region_layout(measure_grid(2, 500, style, 32), style, 32, remaining=1000)
        assert larger['mine_counter'][2]-larger['mine_counter'][0] > widths[1]
    elif style == 'classic':
        assert all(layout['slots'] == 3 for layout in layouts)
        assert widths[1] == smaller['mine_counter'][2]-smaller['mine_counter'][0]
        larger_value = region_layout(measure_grid(2, 500, style, 32), style, 32, remaining=1000)
        assert larger_value['mine_counter'][2]-larger_value['mine_counter'][0] > widths[1]
    else:
        assert widths[1] > smaller['mine_counter'][2]-smaller['mine_counter'][0]


@pytest.mark.parametrize('style,control_height,region_height', [
    ('classic', 25, 42), ('windows7', 27, 27),
    ('microsoft', 26, 90), ('google', 28, 40),
])
@pytest.mark.parametrize('cell', [12, 24, 48])
@pytest.mark.usefixtures("prepared_fonts")
def test_selected_ui_preserves_grid_and_measurements(style, control_height, region_height, cell):
    from synthetic_scenes.minesweeper.geometry import measure_game_region, measure_grid, region_layout
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=9, columns=5, mine_count=5, status='active', progress=.4, seed=42)
    grid, grid_meta = render_board(game, style=style, cell_size=cell)
    image, meta = render_game_region(game, style=style, cell_size=cell)
    grid_size = measure_grid(9, 5, style, cell)
    measurement_options = {}
    if style == 'google':
        measurement_options['remaining'] = int(np.count_nonzero(game['board'] == -1) - np.count_nonzero(game['flags']))
    layout = region_layout(grid_size, style, cell, **measurement_options)
    assert image.size == measure_game_region(9, 5, style, cell, **measurement_options) == layout['size']
    gx, gy = layout['grid_origin']
    assert meta['boxes']['grid'] == (gx, gy, gx+grid_size[0], gy+grid_size[1])
    if style == 'microsoft':
        inset = cell // 4
        assert image.crop((gx + inset, gy + inset, gx + cell - inset, gy + cell - inset)).tobytes() == grid.crop((inset, inset, cell - inset, cell - inset)).tobytes()
    else:
        assert image.crop(meta['boxes']['grid']).tobytes() == grid.tobytes()
    assert meta['style_parameters']['pitch'] == grid_meta['style_parameters']['pitch']
    assert meta['cell_boxes'][0][0] == (gx, gy, gx+cell, gy+cell)
    for name in ('mine_counter', 'timer'):
        assert meta['boxes'][name] == layout[name]
        assert layout[name][3]-layout[name][1] == pytest.approx(control_height)
    if style == 'classic':
        assert layout['header_box'][3]-layout['header_box'][1] == region_height
        reset = layout['reset_button']
        assert (reset[2]-reset[0], reset[3]-reset[1]) == (26, 26)
    elif style == 'windows7':
        assert layout['timer'][3]-layout['timer'][1] == region_height
    elif style == 'microsoft':
        assert layout['size'][1] >= region_height
    else:
        assert layout['header'] == region_height


@pytest.mark.usefixtures("prepared_fonts")
def test_flower_variant():
    game = generate_game(status='lost', progress=.4, seed=42)
    classic, a = render_board(game, style='windows7')
    flower, b = render_board(game, style='windows7', mine_variant='flower')
    assert classic.tobytes() != flower.tobytes()
    assert a['cell_states'] == b['cell_states']
    assert a['cell_boxes'] == b['cell_boxes']
    assert b['style_parameters']['mine_variant'] == 'flower'
    with pytest.raises(ValueError):
        render_board(game, style='classic', mine_variant='flower')


@pytest.mark.parametrize('style', [style for style in STYLES if style not in ('classic', 'microsoft', 'flat', 'rounded')])
@pytest.mark.usefixtures("prepared_fonts")
def test_oversized_timer_saturates_inside_its_box(style):
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(status='active', progress=.4, elapsed_seconds=0)
    baseline, meta = render_game_region(game, style=style, cell_size=8)
    capped, capped_meta = render_game_region({**game, 'elapsed_seconds': 999}, style=style, cell_size=8)
    overflow, overflow_meta = render_game_region(
        {**game, 'elapsed_seconds': 10**20}, style=style, cell_size=8,
    )
    assert overflow_meta['boxes'] == capped_meta['boxes']
    assert overflow.tobytes() == capped.tobytes()
    if style == 'google':
        assert baseline.crop(meta['boxes']['timer']).tobytes() != capped.crop(capped_meta['boxes']['timer']).tobytes()
        return
    assert overflow_meta['boxes'] == meta['boxes']
    left, top, right, bottom = meta['boxes']['timer']
    changed = np.any(np.asarray(baseline) != np.asarray(overflow), axis=2)
    assert changed[top:bottom, left:right].any()
    changed[top:bottom, left:right] = False
    assert not changed.any()


@pytest.mark.usefixtures("prepared_fonts")
def test_classic_oversized_timer_expands_and_preserves_grid():
    from synthetic_scenes.minesweeper.controls import _display_width
    from synthetic_scenes.minesweeper.geometry import measure_game_region
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(status="active", progress=.4, elapsed_seconds=0)
    grid, grid_meta = render_board(game, style="classic", cell_size=8)
    baseline, baseline_meta = render_game_region(game, style="classic", cell_size=8)
    elapsed = 10**20
    overflow, meta = render_game_region({**game, "elapsed_seconds": elapsed},
                                        style="classic", cell_size=8)
    next_image, next_meta = render_game_region({**game, "elapsed_seconds": elapsed + 1},
                                               style="classic", cell_size=8)
    timer = meta["boxes"]["timer"]
    left, top, right, bottom = timer
    baseline_timer = baseline_meta["boxes"]["timer"]
    assert right - left > baseline_timer[2] - baseline_timer[0]
    assert right - left >= _display_width(bottom - top, len(str(elapsed)))
    assert overflow.size == measure_game_region(
        meta["rows"], meta["columns"], "classic", 8, elapsed=elapsed)
    assert next_meta["boxes"] == meta["boxes"]
    assert overflow.crop(timer).tobytes() != next_image.crop(timer).tobytes()
    counter = meta["boxes"]["mine_counter"]
    reset = meta["boxes"]["reset_button"]
    assert counter[2] <= reset[0] and reset[2] <= timer[0]
    gx, gy = meta["grid_origin"]
    assert overflow.crop(meta["boxes"]["grid"]).tobytes() == grid.tobytes()
    assert meta["boxes"]["grid"] == (gx, gy, gx + grid.width, gy + grid.height)
    assert meta["cell_boxes"][0][0] == tuple(
        coordinate + (gx if index % 2 == 0 else gy)
        for index, coordinate in enumerate(grid_meta["cell_boxes"][0][0])
    )
    assert baseline.size[0] < overflow.size[0]


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.usefixtures('prepared_fonts')
def test_native_panel_annotations_and_grid_only_contract(style):
    from synthetic_scenes.minesweeper.renderer import render_game_region

    game = generate_game(rows=3, columns=4, mine_count=1, status='new', seed=42)
    image, metadata = render_game_region(game, style=style, native=True)
    boxes = metadata['boxes']
    assert boxes['game_region'] == (0, 0, image.width(), image.height())
    components = [boxes[name] for name in ('grid', 'mine_counter', 'reset_button', 'timer') if name in boxes]
    assert boxes['game_content'] == tuple((min if i < 2 else max)(box[i] for box in components) for i in range(4))
    _, grid_metadata = render_board(game, style=style, native=True)
    assert set(grid_metadata['boxes']) == {'grid'}
