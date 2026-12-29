"""Render complete grids with grid-local, half-open xyxy annotations."""

from contextlib import contextmanager, nullcontext

import skia
import numpy as np

from ..image_conversion import image_to_pillow
from .board import CellState, get_visible_cells
from . import defaults
from .validation import validate_digit_palette, validate_style, validate_surface_options, validate_symbols
from .geometry import cell_gap, effective_cell_size, measure_grid, validate_cross
from .drawing import font_for, font_text, line, rect
from .digit_palettes import builtin_digit_palette
from .palette import BoardPalette
from .font_defaults import resolve_font_defaults
from .fonts import local_typeface_for
from .symbols import (
    _draw_resolved_flag, _draw_resolved_mine, resolve_flag, resolve_mine,
)
from .styles import classic, flat, google, microsoft, rounded, windows7


STYLES = {
    'classic': classic,
    'windows7': windows7,
    'microsoft': microsoft,
    'google': google,
    'flat': flat,
    'rounded': rounded,
}
RENDERER_IDS = {
    'classic': 'classic_hd',
    'windows7': 'windows7_hd',
    'microsoft': 'microsoft_hd',
    'google': 'google_hd',
    'flat': 'flat_hd',
    'rounded': 'rounded_hd',
}


def _opened_surfaces(game, cells, style):
    """Resolve style-dependent visual surfaces without changing cell labels."""
    opened = ((cells != CellState.HIDDEN) & (cells != CellState.FLAG)
              & (cells != CellState.QUESTION_MARK))
    if style == 'windows7' and game['status'] == 'lost':
        opened |= game['board'] == -1
    return opened


def _neighbors(opened, row, col):
    rows, columns = opened.shape
    return {
        'top': row > 0 and bool(opened[row - 1, col]),
        'bottom': row + 1 < rows and bool(opened[row + 1, col]),
        'left': col > 0 and bool(opened[row, col - 1]),
        'right': col + 1 < columns and bool(opened[row, col + 1]),
        'top_covered': row > 0 and not bool(opened[row - 1, col]),
        'left_covered': col > 0 and not bool(opened[row, col - 1]),
    }


def _draw_content(canvas, x, y, size, state, font, palette, mine_under_flag,
                  symbols, font_sx, font_sy, font_dx, font_dy, *, resolved):
    """Draw symbols independently of the cell surface."""
    if state == CellState.EXPLODED_MINE:
        inset = size * .04
        rect(canvas, x + inset, y + inset, size - 2*inset, size - 2*inset,
             symbols.get('exploded_fill', defaults.EXPLODED_FILL))

    if 1 <= state <= 8:
        font_text(canvas, str(state), x + size/2, y + size/2, font, palette[state - 1],
                  size, font_sx, font_sy, font_dx, font_dy)
    elif state == CellState.QUESTION_MARK:
        font_text(canvas, "?", x + size/2, y + size/2, font, symbols.get("question_mark", palette[6]),
                  size, font_sx, font_sy, font_dx, font_dy)
    elif state in (CellState.FLAG, CellState.FLAG_ON_MINE):
        if mine_under_flag:
            _draw_resolved_mine(canvas, x, y, size, **resolved["mine"])
        _draw_resolved_flag(canvas, x, y, size, **resolved["flag"])
    elif state in (CellState.MINE, CellState.EXPLODED_MINE, CellState.WRONG_FLAG):
        _draw_resolved_mine(canvas, x, y, size, **resolved["mine"])
        if state == CellState.WRONG_FLAG:
            _draw_wrong_flag(canvas, x, y, size, symbols.get('wrong_flag_cross', defaults.WRONG_FLAG_CROSS),
                             **resolved.get("wrong_flag", {}))


def draw_cross(canvas, x, y, size, ink, *, starting=False, span=None, thickness=None,
               cap=skia.Paint.kRound_Cap):
    """Span is the centerline projection on either axis, in cell units."""
    if thickness is None:
        thickness = max(1, size*defaults.STARTING_MARKER_THICKNESS) if starting else size*defaults.WRONG_FLAG_THICKNESS
    if span in (None, defaults.WRONG_FLAG_SPAN) and not starting:
        left, right = x + .2*size, x + .8*size
        top, bottom = y + .2*size, y + .8*size
    else:
        offset = size * ((defaults.STARTING_MARKER_SPAN if span is None else span) / 2)
        cx, cy = x + size/2, y + size/2
        left, right = cx-offset, cx+offset
        top, bottom = cy-offset, cy+offset
    options = {} if cap == skia.Paint.kRound_Cap else {"cap": cap}
    line(canvas, (left, top), (right, bottom), ink, thickness, **options)
    line(canvas, (right, top), (left, bottom), ink, thickness, **options)


def _draw_wrong_flag(canvas, x, y, size, ink, **options):
    draw_cross(canvas, x, y, size, ink, **options)


def _axis_edges(count, pitch, gap):
    """Split internal gaps at their midpoint; keep outer bounds exact."""
    return [0.0] + [float(i*pitch - gap/2) for i in range(1, count)] + [float(count*pitch - gap)]


def _cell_boxes(rows, columns, size, pitch):
    return [
        [(c*pitch, r*pitch, c*pitch + size, r*pitch + size) for c in range(columns)]
        for r in range(rows)
    ]


@contextmanager
def _elevated_cell(canvas, x, y, size, ratio, opened):
    """Apply a cell-local vertical transform to surface or content drawing."""
    canvas.save()
    try:
        canvas.translate(x, y + (size * ratio if opened else 0))
        canvas.scale(1.0, 1.0 - ratio)
        canvas.translate(-x, -y)
        yield
    finally:
        canvas.restore()


def _fit_board_font(font_family, bold, size, font_scale, font_sx, font_sy, font_dx, font_dy,
                    minimum_glyph_height, elevation, capture_scale, pitch_scale=None):
    from .legibility import fit_font, normalized_glyph_bounds
    return fit_font(lambda pixels: font_for(font_family, pixels, bold),
                    size=size, scale=font_scale, sx=font_sx, sy=font_sy,
                    dx=font_dx, dy=font_dy, capture_scale=capture_scale, pitch_scale=pitch_scale, elevation=elevation,
                    minimum_glyph_height=minimum_glyph_height,
                    outline_bounds=normalized_glyph_bounds(font_family, bold))


def glyph_diagnostics(appearance, size, minimum):
    """Preflight the same resolved face and outline fit used by the renderer."""
    style = appearance.get("style", defaults.STYLE)
    face = resolve_font_defaults(style, font_family=appearance.get("font_family"),
                                 bold=appearance.get("bold"), font_scale=appearance.get("font_scale"))
    elevated = style == "microsoft" and appearance.get("microsoft_elevation", defaults.MICROSOFT_ELEVATION)
    elevation = 1 - appearance.get("microsoft_elevation_ratio", defaults.MICROSOFT_ELEVATION_RATIO) if elevated else 1.
    return _fit_board_font(
        face["font_family"], face["bold"], size, face["font_scale"],
        appearance.get("font_sx", defaults.FONT_SX), appearance.get("font_sy", defaults.FONT_SY),
        appearance.get("font_dx", defaults.FONT_DX), appearance.get("font_dy", defaults.FONT_DY),
        minimum, elevation, (1., 1.))[1]


def render_board(
    game,
    *,
    style=defaults.STYLE,
    theme=defaults.THEME,
    cell_size=defaults.CELL_SIZE,
    zoom=defaults.ZOOM,
    minimum_glyph_height=None,
    legibility_capture_scale=None,
    legibility_pitch_scale=None,
    min_flag_size=None,
    min_mine_size=None,
    font_family=None,
    font_scale=None,
    bold=None,
    font_sx=defaults.FONT_SX,
    font_sy=defaults.FONT_SY,
    font_dx=defaults.FONT_DX,
    font_dy=defaults.FONT_DY,
    digit_palette=None,
    palette_override=None,
    region_background=None,
    region_padding_scale=None,
    numeric_appearance=None,  # Game controls are absent from grid-only rendering.
    boundary_ratio=defaults.BOUNDARY_RATIO,
    google_boundary_mode=defaults.GOOGLE_BOUNDARY_MODE,
    classic_bevel_ratio=defaults.CLASSIC_BEVEL_RATIO,
    classic_border_ratio=defaults.CLASSIC_BORDER_RATIO,
    classic_border_orientation=defaults.CLASSIC_BORDER_ORIENTATION,
    windows7_covered_shadow=defaults.WINDOWS7_COVERED_SHADOW,
    windows7_lighting_style=defaults.WINDOWS7_LIGHTING_STYLE,
    microsoft_gap_ratio=defaults.MICROSOFT_GAP_RATIO,
    microsoft_elevation=defaults.MICROSOFT_ELEVATION,
    microsoft_elevation_ratio=defaults.MICROSOFT_ELEVATION_RATIO,
    flat_border_ratio=defaults.FLAT_BORDER_RATIO,
    rounded_gap_ratio=defaults.ROUNDED_GAP_RATIO,
    rounded_radius_ratio=defaults.ROUNDED_RADIUS_RATIO,
    mine_variant=defaults.MINE_VARIANT,
    flag_design=None,
    flag_base=None,
    flag_scale=defaults.FLAG_SCALE,
    flag_sx=defaults.FLAG_SX,
    flag_sy=defaults.FLAG_SY,
    flag_flip=defaults.FLAG_FLIP,
    flag_rotation=defaults.FLAG_ROTATION,
    flag_dx=defaults.FLAG_DX,
    flag_dy=defaults.FLAG_DY,
    mine_design=None,
    mine_scale=defaults.MINE_SCALE,
    mine_sx=defaults.MINE_SX,
    mine_sy=defaults.MINE_SY,
    mine_flip=defaults.MINE_FLIP,
    mine_rotation=defaults.MINE_ROTATION,
    mine_dx=defaults.MINE_DX,
    mine_dy=defaults.MINE_DY,
    starting_marker_span=defaults.STARTING_MARKER_SPAN,
    starting_marker_thickness=defaults.STARTING_MARKER_THICKNESS,
    starting_marker_cap="round",
    wrong_flag_span=defaults.WRONG_FLAG_SPAN,
    wrong_flag_thickness=defaults.WRONG_FLAG_THICKNESS,
    wrong_flag_cap="round",
    min_cross_stroke_width=0.0,
    cell_details=True,
    native=False,
    visible_cells=None,
    starting_markers=None,
    _transparent_background=False,
):
    """Render a board and its annotations.

    boundary_ratio controls Google's covered/revealed boundary as a fraction
    of tile size. google_boundary_mode selects its side or disables it.
    Other styles ignore these parameters.
    Classic geometry ratios control its bevel and revealed border thickness;
    the border orientation selects the two revealed edges. Other styles ignore them.
    Question marks use a covered surface and the style's digit typography.
    They are a procedural extension wherever the reference game lacks them.

    palette_override can replace the paired covered and revealed base colors
    and optionally selected paint roles. The style still controls drawing
    geometry and lighting. Digit overrides retain their existing precedence.
    The question mark follows digit 7 ink unless explicitly overridden.

    Style-default and independently selected symbols both support transformations and
    compatible flag bases.
    An explicit mine design takes precedence over the style-default mine variant.
    Style-specific surface options affect only their named styles. Region
    background and padding are ignored by grid rendering; Google and Flat
    game-region layouts ignore the padding multiplier.

    Scale is the longest ink dimension as a fraction of cell pitch before distortion.
    Rotation is clockwise in degrees after flip and distortion.
    Displacement uses cell pitch and positive values move right or down.
    """
    validate_style(style, theme)
    uses_default_font_family = font_family is None
    resolved_font = resolve_font_defaults(style, font_family=font_family, bold=bold, font_scale=font_scale)
    font_family = resolved_font['font_family']
    font_scale = resolved_font['font_scale']
    bold = resolved_font['bold']
    size = effective_cell_size(cell_size, zoom)
    if not .3 <= font_scale <= .9:
        raise ValueError("font_scale must be between .3 and .9")
    validate_surface_options(
        boundary_ratio=boundary_ratio,
        google_boundary_mode=google_boundary_mode,
        classic_bevel_ratio=classic_bevel_ratio,
        classic_border_ratio=classic_border_ratio,
        classic_border_orientation=classic_border_orientation,
        windows7_covered_shadow=windows7_covered_shadow,
        windows7_lighting_style=windows7_lighting_style,
        microsoft_gap_ratio=microsoft_gap_ratio,
        microsoft_elevation=microsoft_elevation,
        microsoft_elevation_ratio=microsoft_elevation_ratio,
        flat_border_ratio=flat_border_ratio,
        rounded_gap_ratio=rounded_gap_ratio,
        rounded_radius_ratio=rounded_radius_ratio,
    )
    validate_digit_palette(digit_palette)
    validate_symbols(style, flag_design, flag_base, mine_design, mine_variant,
                     flag_transform={"scale": flag_scale, "sx": flag_sx, "sy": flag_sy, "flip": flag_flip,
                                     "rotation": flag_rotation, "dx": flag_dx, "dy": flag_dy},
                     mine_transform={"scale": mine_scale, "sx": mine_sx, "sy": mine_sy, "flip": mine_flip,
                                     "rotation": mine_rotation, "dx": mine_dx, "dy": mine_dy})

    module = STYLES[style]
    digit_colors = builtin_digit_palette(style)
    if digit_palette is not None:
        digit_colors = tuple(digit_palette)

    primary_override = None
    surface_palette = None
    symbol_colors = {}
    windows7_highlights = (1.0, 1.0)
    if palette_override is not None:
        primary_override = BoardPalette.model_validate(palette_override)
        symbol_colors = primary_override.symbol_overrides()
        if primary_override.has_surfaces:
            surface_palette = module.resolve_palette(primary_override)
            if style == 'windows7':
                windows7_highlights = (
                    windows7.highlight_multiplier(primary_override.covered),
                    windows7.highlight_multiplier(primary_override.revealed),
                )

    # Visual-only grids have no gameplay state or hidden minefield.
    if game is None:
        cells = np.asarray(visible_cells)
        if (cells.ndim != 2 or not all(cells.shape) or cells.dtype.kind not in "iu"
                or np.any(cells < 0) or np.any(cells > int(CellState.FLAG_ON_MINE))
                or (style != "windows7" and np.any(cells == CellState.FLAG_ON_MINE))):
            raise ValueError("Invalid visual cell states for board style")
        opened = ((cells != CellState.HIDDEN) & (cells != CellState.FLAG)
                  & (cells != CellState.QUESTION_MARK))
    else:
        cells = get_visible_cells(game) if visible_cells is None else visible_cells
        opened = _opened_surfaces(game, cells, style)
    if game is not None:
        starting_markers = game.get("starting_markers")
    if starting_markers is None:
        starting_markers = np.zeros_like(cells, dtype=bool)
    else:
        starting_markers = np.asarray(starting_markers)
        if (starting_markers.shape != cells.shape or starting_markers.dtype != np.bool_
                or np.any(starting_markers & (cells != CellState.HIDDEN))):
            raise ValueError("starting_markers must mark hidden cells only")
    rows, columns = cells.shape
    gap = cell_gap(style, size, microsoft_gap_ratio=microsoft_gap_ratio,
                   rounded_gap_ratio=rounded_gap_ratio)
    pitch = size + gap
    width, height = measure_grid(rows, columns, style, size, microsoft_gap_ratio=microsoft_gap_ratio,
                                 rounded_gap_ratio=rounded_gap_ratio)
    flag_options = dict(
        design=flag_design, base=flag_base,
        scale=flag_scale, sx=flag_sx, sy=flag_sy, flip=flag_flip,
        dx=flag_dx, dy=flag_dy, rotation=flag_rotation,
    )
    mine_options = dict(
        design=mine_design,
        scale=mine_scale, sx=mine_sx, sy=mine_sy, flip=mine_flip,
        dx=mine_dx, dy=mine_dy, rotation=mine_rotation,
    )
    flag_transformed = (flag_scale, flag_sx, flag_sy, flag_flip, flag_rotation, flag_dx, flag_dy) != (
        defaults.FLAG_SCALE, defaults.FLAG_SX, defaults.FLAG_SY, defaults.FLAG_FLIP,
        defaults.FLAG_ROTATION, defaults.FLAG_DX, defaults.FLAG_DY,
    )
    mine_transformed = mine_design != "asterisk" and (mine_scale, mine_sx, mine_sy, mine_flip, mine_rotation, mine_dx, mine_dy) != (
        defaults.MINE_SCALE, defaults.MINE_SX, defaults.MINE_SY, defaults.MINE_FLIP,
        defaults.MINE_ROTATION, defaults.MINE_DX, defaults.MINE_DY,
    )
    record_flag = flag_design is not None or style == "windows7" or flag_base is not None or flag_transformed
    record_mine = mine_design is not None or mine_transformed
    symbol_parameters = {
        **({f"flag_{name}": value for name, value in flag_options.items()} if record_flag else {}),
        **({f"mine_{name}": value for name, value in mine_options.items()} if record_mine else {}),
    }
    flag_resolution = resolve_flag(
        style, fill=symbol_colors.get("flag_fill"), ink=symbol_colors.get("flag_ink"),
        design=flag_design, base=flag_base,
    )
    mine_resolution = resolve_mine(
        style, mine_variant, body=symbol_colors.get("mine_body"), design=mine_design,
    )

    def cross_options(span, thickness, cap, minimum):
        validate_cross(span, thickness, cap, minimum)
        return {
            "span": span,
            "thickness": max(size * thickness, minimum),
            "cap": {"round": skia.Paint.kRound_Cap, "flat": skia.Paint.kButt_Cap,
                    "square": skia.Paint.kSquare_Cap}[cap],
        }

    starting_options = cross_options(starting_marker_span, starting_marker_thickness,
                                     starting_marker_cap, max(1.0, min_cross_stroke_width))
    resolved_symbols = {
        "wrong_flag": cross_options(wrong_flag_span, wrong_flag_thickness,
                                    wrong_flag_cap, min_cross_stroke_width),
        "flag": {
            **flag_resolution,
            **{key: value for key, value in flag_options.items() if key not in ("design", "base")},
            "pitch": pitch,
        },
        "mine": {
            **mine_resolution,
            **{key: value for key, value in mine_options.items() if key != "design"},
            "pitch": pitch,
        },
    }

    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    background = (skia.ColorTRANSPARENT if _transparent_background and style in ("microsoft", "rounded")
                  else module.background_color(palette=surface_palette) if style in ("microsoft", "rounded")
                  else skia.ColorWHITE)
    canvas.clear(background)
    if uses_default_font_family and local_typeface_for(font_family, bold) is None:
        raise ValueError(f"Default font {font_family!r} does not support weight {700 if bold else 400}")
    font = font_for(font_family, size*font_scale, bold)
    legibility = {}
    if any(value is not None for value in (minimum_glyph_height, min_flag_size, min_mine_size)):
        from .legibility import fit_symbol, validate_capture_scale
        capture_scale = (validate_capture_scale(legibility_capture_scale)
                         if legibility_capture_scale is not None else (1., 1.))
        pitch_scale = (validate_capture_scale(legibility_pitch_scale)
                       if legibility_pitch_scale is not None else (1., 1.))
        elevation = 1 - microsoft_elevation_ratio if style == 'microsoft' and microsoft_elevation else 1.
    if minimum_glyph_height is not None:
        font, font_record = _fit_board_font(
            font_family, bold, size, font_scale, font_sx, font_sy, font_dx, font_dy,
            minimum_glyph_height, elevation, capture_scale, pitch_scale)
        legibility['font'] = font_record
    if min_flag_size is not None or min_mine_size is not None:
        for kind in ('flag', 'mine'):
            options = resolved_symbols[kind]
            if options["design"] == "asterisk":
                continue
            minimum = min_flag_size if kind == "flag" else min_mine_size
            if minimum is None:
                continue
            record = fit_symbol(kind, options, size=size, pitch=pitch, minimum=minimum,
                                capture_scale=capture_scale, pitch_scale=pitch_scale, elevation=elevation)
            options['scale'] *= record['multiplier']
            legibility[kind] = record
        # Enlarged symbols must use the same two-pass order as explicit transforms.
        if 'flag' in legibility:
            flag_transformed |= legibility['flag']['multiplier'] > 1
        if 'mine' in legibility:
            mine_transformed |= legibility['mine']['multiplier'] > 1

    if mine_resolution["design"] == "asterisk":
        resolved_symbols["mine"]["font"] = font
        resolved_symbols["mine"]["font_transform"] = (font_sx, font_sy, font_dx, font_dy)

    # Share the overlay predicate between drawing and visual annotations.
    mine_under_flags = ((cells == CellState.FLAG_ON_MINE) if game is None else
        (cells == CellState.FLAG) & (game["board"] == -1)
        & (style == "windows7" and game["status"] == "lost"))

    def draw_content(row, col, state):
        if starting_markers[row, col]:
            ink = symbol_colors.get("starting_marker", defaults.STARTING_MARKER)
            draw_cross(canvas, col*pitch, row*pitch, size, ink, starting=True, **starting_options)
            return
        mine_under_flag = bool(mine_under_flags[row, col])
        _draw_content(
            canvas, col * pitch, row * pitch, size, state, font, digit_colors, mine_under_flag,
            symbol_colors, font_sx, font_sy, font_dx, font_dy, resolved=resolved_symbols,
        )

    # Preserve the established independent-symbol pass and Windows 7 flag ordering.
    # Default symbol transforms can also carry ink into a neighboring cell.
    two_pass_drawing = (
        mine_design is not None or flag_design is not None or mine_transformed or flag_transformed
        or (style == "windows7" and np.isin(cells, (CellState.FLAG, CellState.FLAG_ON_MINE)).any())
    )
    elevate = style == 'microsoft' and microsoft_elevation
    surface_options = {"palette": surface_palette}
    if style == "classic":
        surface_options.update(
            bevel_ratio=classic_bevel_ratio,
            border_ratio=classic_border_ratio,
            border_orientation=classic_border_orientation,
        )
    elif style == "windows7":
        surface_options.update(
            rows=rows, columns=columns, covered_shadow=windows7_covered_shadow,
            lighting_style=windows7_lighting_style, highlight_multipliers=windows7_highlights,
        )
    elif style == "microsoft":
        surface_options["draw_outline"] = not elevate
    elif style == "flat":
        surface_options["border_ratio"] = flat_border_ratio
    elif style == "rounded":
        surface_options["radius_ratio"] = rounded_radius_ratio
    for row in range(rows):
        for col in range(columns):
            x = col*pitch
            y = row*pitch
            state = int(cells[row, col])
            is_open = bool(opened[row, col])
            neighbors = (_neighbors(opened, row, col)
                         if style == "windows7" and is_open and windows7_covered_shadow else {})

            if elevate and not is_open:
                microsoft.draw_elevation_sidewall(
                    canvas, x, y, size, theme, state == CellState.FLAG,
                    microsoft_elevation_ratio, palette=surface_palette,
                )
            transform = (_elevated_cell(canvas, x, y, size, microsoft_elevation_ratio, is_open)
                         if elevate else nullcontext())
            with transform:
                module.draw_surface(
                    canvas, x, y, size, is_open, row, col, theme, neighbors, **surface_options,
                )
                if (style == 'google' and google_boundary_mode != 'none' and
                        is_open == (google_boundary_mode == 'revealed')):
                    google.draw_boundary(canvas, x, y, size, theme, opened, row, col,
                                         boundary_ratio, palette=surface_palette)
                if style == 'microsoft' and state == CellState.FLAG:
                    microsoft.draw_flag_surface(canvas, x, y, size, palette=surface_palette,
                                                draw_outline=not elevate)
                if not two_pass_drawing:
                    draw_content(row, col, state)

    if two_pass_drawing:
        for row in range(rows):
            for col in range(columns):
                transform = (_elevated_cell(canvas, col*pitch, row*pitch, size,
                                            microsoft_elevation_ratio, bool(opened[row, col]))
                             if elevate else nullcontext())
                with transform:
                    draw_content(row, col, int(cells[row, col]))

    if elevate:
        for row in range(rows):
            for col in range(columns):
                microsoft.draw_elevation_outline(
                    canvas, col*pitch, row*pitch, size, bool(opened[row, col]),
                    int(cells[row, col]) == CellState.FLAG, microsoft_elevation_ratio,
                    palette=surface_palette,
                )

    # Keep annotations independent of the CNN's eventual label scheme.
    parameters = {
        'cell_size': size,
        'base_cell_size': cell_size,
        'zoom': zoom,
        'cell_width': size,
        'cell_height': size,
        'pitch_x': pitch,
        'pitch_y': pitch,
        'gap': gap,
        'pitch': pitch,
        'font_family': font_family,
        'font_scale': font_scale,
        "bold": bold,
        "font_sx": font_sx,
        "font_sy": font_sy,
        "font_dx": font_dx,
        "font_dy": font_dy,
        'digit_palette': list(digit_colors),
        'mine_variant': (mine_variant if style != 'windows7' or mine_design is None else
                         'flower' if mine_resolution['design'] == 'flower' else 'classic'),
        "starting_marker_span": starting_marker_span,
        "starting_marker_thickness": starting_marker_thickness,
        "starting_marker_cap": starting_marker_cap,
        "starting_marker_stroke_width": starting_options["thickness"],
        "wrong_flag_span": wrong_flag_span,
        "wrong_flag_thickness": wrong_flag_thickness,
        "wrong_flag_cap": wrong_flag_cap,
        "wrong_flag_stroke_width": resolved_symbols["wrong_flag"]["thickness"],
        "min_cross_stroke_width": min_cross_stroke_width,
        **symbol_parameters,
    }
    if legibility:
        parameters['symbol_legibility'] = legibility
    if style == 'google':
        parameters['boundary_ratio'] = boundary_ratio
    if primary_override is not None:
        parameters['palette_override'] = primary_override.model_dump(exclude_none=True)
        parameters['effective_palette'] = {
            'surfaces': surface_palette,
            'symbol_overrides': symbol_colors,
            'question_mark': symbol_colors.get('question_mark', digit_colors[6]),
        }

    metadata = {
        'boxes': {'grid': (0, 0, width, height)},
        'grid_origin': (0, 0),
        'rows': rows,
        'columns': columns,
        'style': style,
        'renderer': RENDERER_IDS[style],
        'source': 'synthetic',
        'theme': theme,
        'style_parameters': parameters,
    }
    if game is not None:
        metadata.update(generation_mode=game.get('generation_mode', 'normal'),
                        target_number=game.get('target_number'), target_position=game.get('target_position'),
                        board_seed=game.get('seed'), status=game['status'])
    if cell_details:
        appearances = cells.copy()
        appearances[mine_under_flags] = CellState.FLAG_ON_MINE
        metadata.update(x_edges=_axis_edges(columns, pitch, gap),
                        y_edges=_axis_edges(rows, pitch, gap),
                        cell_boxes=_cell_boxes(rows, columns, size, pitch),
                        cell_states=appearances.tolist(), opened_surfaces=opened.tolist(),
                        starting_markers=starting_markers.tolist())
    image = surface.makeImageSnapshot()
    return (image if native else image_to_pillow(image)), metadata


def render_visual_board(cells, **board_options):
    """Render a canonical visual-state grid without generating gameplay."""
    from .visual_board import VisualBoard
    if isinstance(cells, VisualBoard):
        board_options["starting_markers"] = cells.starting_markers
        cells = cells.cells
    return render_board(None, visible_cells=cells, **board_options)


def render_game_region(game, **board_options):
    """Render game chrome and grid; see game_region.render_game_region."""
    from .game_region import render_game_region as render_region

    return render_region(game, **board_options)
