import json

import numpy as np
import pytest
from pydantic import ValidationError

pytest.importorskip('skia')

from synthetic_scenes.minesweeper.board import CellState, generate_game
from synthetic_scenes.minesweeper.renderer import STYLES, render_board
from synthetic_scenes.render import render_scene
from synthetic_scenes.schema import GameAppearance


PALETTES = [
    pytest.param('#b0b0b0', '#f5f5f5', id='light-neutral'),
    pytest.param('#080808', '#414141', id='dark-neutral'),
    pytest.param('#eeeeee', '#161616', id='covered-brighter'),
    pytest.param('#264b72', '#e1af74', id='chromatic'),
]


def _rgb(value):
    return tuple(bytes.fromhex(value[1:]))


def _center(image, box):
    x, y, right, bottom = box
    return tuple(map(int, image[(y + bottom) // 2, (x + right) // 2]))


def test_override_validation_normalizes_colors_and_checks_style_compatibility():
    appearance = GameAppearance(
        style='google', palette_override={'covered': '#ABabAB', 'revealed': '#010203', 'boundary': '#343434'},
    )
    assert appearance.palette_override.covered == '#ababab'
    assert appearance.palette_override.revealed == '#010203'


@pytest.mark.parametrize('style, overrides', [
    ('classic', {'covered': None}),
    ('classic', {'revealed': None}),
    ('classic', {'covered': '#ffffff00'}),
    ('classic', {'revealed': 'ffffff'}),
    ('classic', {'revealed': '#123XYZ'}),
    ('classic', {'revealed': (256, -1, 40)}),
    ('classic', {'flag_fill': 128}),
    ('classic', {'unknown': '#111111'}),
    ('classic', {'covered_alt': '#222222'}),
    ('windows7', {'flag_surface': '#222222'}),
    ('microsoft', {'boundary': '#222222'}),
    ('google', {'gap_background': '#222222'}),
    ('google', {'revealed_edge': '#222222'}),
])
def test_bad_colors_unknown_fields_and_unused_style_roles_are_rejected(style, overrides):
    palette = {'covered': '#eeeeee', 'revealed': '#111111', **overrides}
    with pytest.raises(ValidationError):
        GameAppearance(style=style, palette_override=palette)
    with pytest.raises(ValueError):
        render_board(generate_game(), style=style, palette_override=palette)


@pytest.mark.parametrize('style', STYLES)
@pytest.mark.parametrize('covered,revealed', PALETTES)
def test_surface_roles_and_brightness_ordering(style, covered, revealed):
    game = generate_game(rows=2, columns=4, mine_count=0)
    cells = np.array([[9, 9, 0, 0], [9, 9, 0, 0]])
    palette = {'covered': covered, 'revealed': revealed}
    image, annotation = render_board(
        game, style=style, palette_override=palette, visible_cells=cells, boundary_ratio=0,
    )
    pixels = np.asarray(image)
    boxes = annotation['cell_boxes']
    covered_pixel, revealed_pixel = (_center(pixels, boxes[0][index]) for index in (0, 2))
    assert (sum(covered_pixel) > sum(revealed_pixel)) == (sum(_rgb(covered)) > sum(_rgb(revealed)))
    assert annotation['opened_surfaces'] == [[False, False, True, True]] * 2
    assert annotation['style_parameters']['palette_override'] == palette
    if style == 'windows7':
        # Its glass shading varies with board position and inside each tile.
        assert len(np.unique(pixels[5:27, 5:27].reshape(-1, 3), axis=0)) > 1
    else:
        assert covered_pixel == _rgb(covered)
        assert revealed_pixel == _rgb(revealed)
        if style != 'google':
            assert _center(pixels, boxes[1][1]) == covered_pixel
            assert _center(pixels, boxes[1][3]) == revealed_pixel


def test_classic_bevel_and_recess_use_independent_edge_colors():
    game = generate_game(rows=1, columns=2, mine_count=0)
    palette = {'covered': '#777777', 'revealed': '#222222',
               'covered_edge': '#aa0000', 'revealed_edge': '#0000aa'}
    image, annotation = render_board(game, palette_override=palette, visible_cells=np.array([[9, 0]]))
    pixels = np.asarray(image)
    roles = annotation['style_parameters']['effective_palette']['surfaces']
    assert tuple(pixels[1, 1]) == _rgb(roles['covered_highlight']) == (173, 173, 173)
    assert tuple(pixels[30, 30]) == _rgb('#aa0000')
    assert tuple(pixels[0, 32]) == _rgb('#0000aa')
    assert tuple(pixels[12, 44]) == _rgb('#222222')


def test_microsoft_gap_and_distinct_flag_tile_use_palette_without_geometry_changes():
    game = generate_game(rows=1, columns=3, mine_count=0)
    cells = np.array([[9, 10, 0]])
    palette = {'covered': '#222222', 'revealed': '#eeeeee',
               'gap_background': '#775533', 'flag_surface': '#99bb77'}
    baseline_image, baseline = render_board(game, style='microsoft', visible_cells=cells)
    image, annotation = render_board(game, style='microsoft', visible_cells=cells, palette_override=palette)
    pixels = np.asarray(image)
    assert image.size == baseline_image.size == (102, 32)
    assert annotation['x_edges'] == baseline['x_edges'] == [0, 33.5, 68.5, 102]
    assert annotation['cell_boxes'] == baseline['cell_boxes']
    assert tuple(pixels[16, 33]) == _rgb('#775533')
    assert _center(pixels, annotation['cell_boxes'][0][1]) == _rgb('#99bb77')
    assert annotation['opened_surfaces'] == [[False, False, True]]


def test_google_explicit_checkerboard_parity_and_covered_side_boundary():
    game = generate_game(rows=2, columns=4, mine_count=0)
    cells = np.array([[9, 9, 0, 0], [9, 9, 0, 0]])
    palette = {'covered': '#eeeeee', 'covered_alt': '#c0c0c0',
               'revealed': '#202020', 'revealed_alt': '#303030', 'boundary': '#bb4477'}
    image, annotation = render_board(
        game, style='google', visible_cells=cells, palette_override=palette, boundary_ratio=.125,
        google_boundary_mode='covered',
    )
    pixels = np.asarray(image)
    boxes = annotation['cell_boxes']
    first = [_center(pixels, box) for box in boxes[0]]
    second = [_center(pixels, box) for box in boxes[1]]
    assert first == [_rgb(palette[key]) for key in ('covered', 'covered_alt', 'revealed', 'revealed_alt')]
    assert second == [first[1], first[0], first[3], first[2]]
    assert tuple(pixels[15, 62]) == _rgb(palette['boundary'])
    assert tuple(pixels[15, 65]) == _rgb(palette['revealed'])


def test_google_derives_distinct_checkerboard_colors_at_both_rgb_extremes():
    game = generate_game(rows=1, columns=2, mine_count=0)
    _, metadata = render_board(
        game, style='google', palette_override={'covered': '#000000', 'revealed': '#ffffff'},
    )
    roles = metadata['style_parameters']['effective_palette']['surfaces']
    assert roles['covered'] == ['#000000', '#1f1f1f']
    assert roles['revealed'] == ['#ffffff', '#e0e0e0']


def test_explicit_board_symbol_inks_and_existing_digit_precedence():
    game = generate_game(rows=1, columns=6, mine_count=0)
    cells = np.array([[CellState.SEVEN, CellState.QUESTION_MARK, CellState.FLAG,
                       CellState.MINE, CellState.EXPLODED_MINE, CellState.WRONG_FLAG]])
    palette = {'covered': '#dddddd', 'revealed': '#101010', 'question_mark': '#006600',
               'flag_fill': '#f000a0', 'flag_ink': '#0033ff', 'mine_body': '#ff7700',
               'exploded_fill': '#aa0088', 'wrong_flag_cross': '#00ffff'}
    digits = ['#ffffff'] * 8
    image, metadata = render_board(
        game, style='google', cell_size=40, boundary_ratio=0, visible_cells=cells,
        palette_override=palette, digit_palette=digits,
    )
    pixels = np.asarray(image)
    params = metadata['style_parameters']
    assert params['digit_palette'] == digits
    assert params['effective_palette']['question_mark'] == '#006600'
    assert pixels[8:32, 8:32].max() > 200
    marker = pixels[8:32, 48:72].astype(int)
    assert (marker[..., 1] - marker[..., 0]).max() > 40
    assert tuple(pixels[12, 103]) == _rgb(palette['flag_fill'])
    assert tuple(pixels[28, 95]) == _rgb(palette['flag_ink'])
    assert tuple(pixels[20, 140]) == _rgb(palette['mine_body'])
    assert tuple(pixels[4, 164]) == _rgb(palette['exploded_fill'])
    assert tuple(pixels[12, 212]) == _rgb(palette['wrong_flag_cross'])
    del palette['question_mark']
    _, fallback = render_board(
        game, style='google', visible_cells=cells, palette_override=palette,
        digit_palette=['#123456'] * 8,
    )
    assert fallback['style_parameters']['effective_palette']['question_mark'] == '#123456'


def _lost_scene(style, mode, **appearance):
    return {
        'mode': mode, 'seed': 42,
        'windows': [{'type': 'minesweeper', 'content': {
            'rows': 9, 'columns': 9, 'mine_count': 10, 'status': 'lost',
            'progress': .85, 'seed': 42, 'appearance': {'style': style, **appearance},
        }}],
    }


@pytest.mark.parametrize('style,variant', [(style, 'classic') for style in STYLES] + [('windows7', 'flower')])
@pytest.mark.parametrize('mode', ['grid', 'game'])
def test_custom_palette_changes_appearance_without_touching_game_geometry_or_identity(style, variant, mode):
    palette = {'covered': '#773355', 'revealed': '#ddeecc', 'mine_body': '#44ff44'}
    baseline_image, _, baseline = render_scene(
        _lost_scene(style, mode, mine_variant=variant), details=('cell', 'mine'),
    )
    request = _lost_scene(style, mode, mine_variant=variant, palette_override=palette)
    image, resolved, custom = render_scene(request, details=('scene', 'cell', 'mine'))
    repeat, _, repeat_annotations = render_scene(request, details=('scene', 'cell', 'mine'))
    old, new = baseline['boards'][0], custom['boards'][0]
    assert custom == repeat_annotations and image.tobytes() == repeat.tobytes()
    assert image.size == baseline_image.size and image.tobytes() != baseline_image.tobytes()
    for key in ('rows', 'columns', 'board_id', 'game_state_id', 'mine_positions', 'boxes',
                'x_edges', 'y_edges', 'cell_boxes', 'cell_states', 'opened_surfaces'):
        assert new[key] == old[key]
    states, opened = np.asarray(new['cell_states']), np.asarray(new['opened_surfaces'])
    assert (states == CellState.FLAG).any()
    assert np.all(opened[states == CellState.FLAG] == (style == 'windows7'))
    assert {CellState.MINE, CellState.EXPLODED_MINE, CellState.WRONG_FLAG} <= set(states.ravel())
    assert new['style_parameters']['mine_variant'] == variant
    assert new['style_parameters']['palette_override'] == palette
    assert json.loads(json.dumps(new['style_parameters'])) == new['style_parameters']
    assert resolved['windows'][0]['content']['appearance']['palette_override'] == palette
    if mode == 'game':
        changed = np.any(np.asarray(image) != np.asarray(baseline_image), axis=2)
        left, top, right, bottom = new['boxes']['grid']
        changed[top:bottom, left:right] = False
        assert not changed.any()


@pytest.mark.parametrize('variant', ['classic', 'flower'])
def test_windows7_mine_ink_changes_both_ordinary_mines_and_opened_flags(variant):
    palette = {'covered': '#333333', 'revealed': '#dddddd'}
    previous, _, _ = render_scene(_lost_scene('windows7', 'grid', mine_variant=variant, palette_override=palette))
    current, _, annotations = render_scene(
        _lost_scene('windows7', 'grid', mine_variant=variant,
                    palette_override={**palette, 'mine_body': '#cc00bb'}), details=('cell',),
    )
    board = annotations['boards'][0]
    changed = np.any(np.asarray(previous) != np.asarray(current), axis=2)
    kinds = set()
    for row, states in enumerate(board['cell_states']):
        for column, state in enumerate(states):
            if state in (CellState.MINE, CellState.FLAG, CellState.WRONG_FLAG, CellState.EXPLODED_MINE):
                x, y, right, bottom = board['cell_boxes'][row][column]
                if changed[y:bottom, x:right].any():
                    kinds.add(state)
                changed[y:bottom, x:right] = False
    assert {CellState.MINE, CellState.FLAG} <= kinds
    assert not changed.any()


def test_default_google_grid_pixels_match_legacy_checkerboard():
    game = generate_game(rows=2, columns=3, mine_count=0)
    image, annotation = render_board(game, style='google', cell_size=12)
    pixels = np.array([[_rgb('#aad751'), _rgb('#a2d149'), _rgb('#aad751')],
                       [_rgb('#a2d149'), _rgb('#aad751'), _rgb('#a2d149')]], dtype=np.uint8)
    expected = np.repeat(np.repeat(pixels, 12, axis=0), 12, axis=1)
    np.testing.assert_array_equal(np.asarray(image), expected)
    assert 'palette_override' not in annotation['style_parameters']


@pytest.mark.parametrize('style', STYLES)
def test_explicit_none_preserves_legacy_configuration_pixels_and_annotations(style):
    game = generate_game(status='lost', progress=.85, seed=42)
    theme = 'blue' if 'blue' in STYLES[style].THEMES else 'default'
    baseline, reference = render_board(game, style=style, theme=theme)
    unchanged, annotations = render_board(game, style=style, theme=theme, palette_override=None)
    assert unchanged.tobytes() == baseline.tobytes()
    assert annotations == reference


def test_classic_highlight_override_validation_and_serialization():
    palette = {'covered': '#777777', 'revealed': '#dddddd', 'covered_highlight': '#AB12EF'}
    appearance = GameAppearance(style='classic', palette_override=palette)
    assert appearance.palette_override.covered_highlight == '#ab12ef'
    serialized = appearance.model_dump(exclude_none=True)['palette_override']
    assert serialized['covered_highlight'] == '#ab12ef'
    assert GameAppearance.model_validate(appearance.model_dump()).palette_override == appearance.palette_override
    assert 'covered_highlight' not in GameAppearance(
        style='classic', palette_override={'covered': '#777777', 'revealed': '#dddddd'},
    ).model_dump(exclude_none=True)['palette_override']
    with pytest.raises(ValidationError):
        GameAppearance(style='classic', palette_override={**palette, 'covered_highlight': '#bad'})
    for style in ('windows7', 'microsoft', 'google', 'flat', 'rounded'):
        with pytest.raises(ValidationError):
            GameAppearance(style=style, palette_override=palette)
        with pytest.raises(ValueError):
            render_board(generate_game(), style=style, palette_override=palette)


def test_classic_highlight_override_renders_and_forwards_through_scene():
    palette = {'covered': '#777777', 'revealed': '#dddddd', 'covered_highlight': '#00aaee'}
    cells = np.array([[CellState.HIDDEN, CellState.REVEALED_EMPTY]])
    game = generate_game(rows=1, columns=2, mine_count=0)
    image, metadata = render_board(game, style='classic', visible_cells=cells, palette_override=palette)
    assert tuple(np.asarray(image)[1, 1]) == _rgb(palette['covered_highlight'])
    assert metadata['style_parameters']['effective_palette']['surfaces']['covered_highlight'] == '#00aaee'
    _, resolved, annotations = render_scene(
        _lost_scene('classic', 'grid', palette_override=palette), details=('scene',),
    )
    assert resolved['windows'][0]['content']['appearance']['palette_override'] == palette
    assert annotations['boards'][0]['style_parameters']['palette_override'] == palette
    assert annotations['boards'][0]['style_parameters']['effective_palette']['surfaces']['covered_highlight'] == '#00aaee'


@pytest.mark.parametrize('role,resolved_role', [
    ('covered_dark', 'dark'), ('covered_light', 'light'),
    ('revealed_dark', 'opened_dark'), ('revealed_light', 'opened_light'),
])
def test_windows7_endpoint_partial_overrides_and_schema(role, resolved_role):
    from synthetic_scenes.minesweeper.styles import windows7

    base = {'covered': '#808080', 'revealed': '#c0c0c0'}
    override = {**base, role: '#Ab12Ef'}
    appearance = GameAppearance(style='windows7', palette_override=override)
    assert getattr(appearance.palette_override, role) == '#ab12ef'
    serialized = appearance.model_dump(exclude_none=True)['palette_override']
    assert serialized[role] == '#ab12ef'
    assert GameAppearance.model_validate(appearance.model_dump()).palette_override == appearance.palette_override
    default = windows7.resolve_palette(GameAppearance(style='windows7', palette_override=base).palette_override)
    resolved = windows7.resolve_palette(appearance.palette_override)
    assert resolved[resolved_role] == '#ab12ef'
    for key in ('dark', 'light', 'opened_dark', 'opened_light', 'edge', 'opened_edge', 'glass_shadow'):
        if key != resolved_role:
            assert resolved[key] == default[key]
    for style in ('classic', 'microsoft', 'google', 'flat', 'rounded'):
        with pytest.raises(ValidationError):
            GameAppearance(style=style, palette_override=override)
        with pytest.raises(ValueError):
            render_board(generate_game(), style=style, palette_override=override)
    with pytest.raises(ValidationError):
        GameAppearance(style='windows7', palette_override={**base, role: '#xyzxyz'})


def test_windows7_all_endpoints_forward_through_scene():
    palette = {
        'covered': '#607080', 'revealed': '#c0d0e0',
        'covered_dark': '#112233', 'covered_light': '#8899aa',
        'revealed_dark': '#667788', 'revealed_light': '#eeddcc',
    }
    request = _lost_scene('windows7', 'grid', palette_override=palette)
    _, resolved, annotations = render_scene(request, details=('scene', 'cell'))
    assert resolved['windows'][0]['content']['appearance']['palette_override'] == palette
    params = annotations['boards'][0]['style_parameters']
    assert params['palette_override'] == palette
    surfaces = params['effective_palette']['surfaces']
    assert [surfaces[key] for key in ('dark', 'light', 'opened_dark', 'opened_light')] == [
        palette[key] for key in ('covered_dark', 'covered_light', 'revealed_dark', 'revealed_light')
    ]


@pytest.mark.parametrize('role,resolved_role', [
    ('covered_rim', 'covered_rim'), ('revealed_rim', 'revealed_rim'),
    ('flag_rim', 'flag_rim'), ('flag_edge', 'flag_outline'),
])
def test_microsoft_rim_and_flag_edge_partial_overrides(role, resolved_role):
    from synthetic_scenes.minesweeper.styles import microsoft

    base = {'covered': '#808080', 'revealed': '#c0c0c0'}
    appearance = GameAppearance(style='microsoft', palette_override={**base, role: '#Ab12Ef'})
    assert getattr(appearance.palette_override, role) == '#ab12ef'
    assert appearance.model_dump(exclude_none=True)['palette_override'][role] == '#ab12ef'
    assert GameAppearance.model_validate(appearance.model_dump()).palette_override == appearance.palette_override
    default = microsoft.resolve_palette(GameAppearance(style='microsoft', palette_override=base).palette_override)
    resolved = microsoft.resolve_palette(appearance.palette_override)
    assert resolved[resolved_role] == '#ab12ef'
    assert all(resolved[key] == value for key, value in default.items() if key != resolved_role)
    for style in ('classic', 'windows7', 'google', 'flat', 'rounded'):
        with pytest.raises(ValidationError):
            GameAppearance(style=style, palette_override={**base, role: '#123456'})
        with pytest.raises(ValueError):
            render_board(generate_game(), style=style, palette_override={**base, role: '#123456'})
    with pytest.raises(ValidationError):
        GameAppearance(style='microsoft', palette_override={**base, role: '#invalid'})


def test_microsoft_auxiliary_roles_forward_through_scene():
    palette = {'covered': '#607080', 'revealed': '#c0d0e0', 'covered_rim': '#223344',
               'revealed_rim': '#667788', 'flag_rim': '#556677', 'flag_edge': '#334455'}
    _, resolved, annotations = render_scene(
        _lost_scene('microsoft', 'grid', palette_override=palette), details=('scene', 'cell'),
    )
    assert resolved['windows'][0]['content']['appearance']['palette_override'] == palette
    params = annotations['boards'][0]['style_parameters']
    assert params['palette_override'] == palette
    surfaces = params['effective_palette']['surfaces']
    assert [surfaces[key] for key in ('covered_rim', 'revealed_rim', 'flag_rim', 'flag_outline')] == [
        palette[key] for key in ('covered_rim', 'revealed_rim', 'flag_rim', 'flag_edge')
    ]
