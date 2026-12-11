"""Compose style-specific panels and grid-local annotations using Skia."""
import numpy as np
import skia
from pydantic import TypeAdapter

from .palette import RGB

from ..coordinates import transform_board, transform_numeric_displays
from ..image_conversion import image_to_pillow
from . import defaults
from .defaults import REGION_BACKGROUND_DEFAULTS
from .drawing import color
from .geometry import (cell_gap, displayed_elapsed, effective_cell_size, measure_grid,
                       numeric_render_window, region_layout, validate_region_padding_scale)
from .validation import validate_style
from .symbols import resolve_mine
from .regions import STYLES
from .renderer import render_board


def render_game_region(game, *, native=False, region_background=None, region_padding_scale=None, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, numeric_min_ink_gap=0., numeric_component=None, capture_resize_factor=1., capture_blur=0., **board_options):
    """Render a full game panel, or a bounded numeric-control source window.

    The numeric mode retains the logical game layout and control artwork, but
    does not draw the grid. Its annotations are window-local and may extend
    outside the window (neighbor exclusion and crop validation use these boxes).
    It is not a full-board image and must not be used for grid supervision.
    """
    if region_padding_scale is not None:
        validate_region_padding_scale(region_padding_scale)
    if region_background is not None:
        region_background = TypeAdapter(RGB).validate_python(region_background)
    if numeric_component is not None:
        return _render_numeric_region(game, numeric_component, native=native,
                                      region_background=region_background, region_padding_scale=region_padding_scale,
                                      numeric_typography=numeric_typography, numeric_appearance=numeric_appearance,
                                      numeric_scale=numeric_scale, numeric_min_ink_gap=numeric_min_ink_gap, capture_resize_factor=capture_resize_factor,
                                      capture_blur=capture_blur, **board_options)
    grid, metadata = render_board(
        game, native=True, _transparent_background=True, **board_options,
    )
    style = metadata['style']
    parameters = metadata['style_parameters']
    grid_size = (grid.width(), grid.height())
    remaining = int(np.count_nonzero(game['board'] == -1) - np.count_nonzero(game['flags']))
    elapsed = displayed_elapsed(style, game["elapsed_seconds"])
    layout = region_layout(grid_size, style, parameters['cell_size'], parameters['zoom'],
                           tile_gap=parameters['gap'], remaining=remaining, elapsed=elapsed,
                           region_padding_scale=region_padding_scale, numeric_typography=numeric_typography, numeric_appearance=numeric_appearance, numeric_scale=numeric_scale, numeric_min_ink_gap=numeric_min_ink_gap)
    width, height = layout['size']
    gx, gy = layout['grid_origin']
    # Draw flush styles at native coordinates before adding exterior padding.
    # This keeps antialiased controls identical regardless of the canvas offset.
    compose_padding = style in ("google", "flat") and region_padding_scale is not None
    draw_layout = layout
    if compose_padding:
        draw_layout = region_layout(grid_size, style, parameters['cell_size'], parameters['zoom'],
                                    tile_gap=parameters['gap'], remaining=remaining, elapsed=elapsed,
                                    numeric_typography=numeric_typography, numeric_appearance=numeric_appearance, numeric_scale=numeric_scale, numeric_min_ink_gap=numeric_min_ink_gap)
    surface = skia.Surface(*draw_layout['size'])
    canvas = surface.getCanvas()
    draw_options = {"grid": grid} if style == "microsoft" else {}
    if region_background is not None:
        draw_options["region_background"] = region_background
    displays = STYLES[style].draw(
        canvas, draw_layout, grid_size, metadata["theme"],
        parameters["mine_variant"], game["status"], remaining, elapsed,
        metadata["rows"], metadata["columns"], **draw_options,
    )
    if style != "microsoft":
        canvas.drawImage(grid, *draw_layout['grid_origin'])
    image = surface.makeImageSnapshot()
    if compose_padding:
        outer = (width - draw_layout['size'][0]) // 2
        surface = skia.Surface(width, height)
        canvas = surface.getCanvas()
        background = region_background if region_background is not None else REGION_BACKGROUND_DEFAULTS[style]
        canvas.clear(color(background))
        canvas.drawImage(image, outer, outer)
        image = surface.makeImageSnapshot()
        displays = transform_numeric_displays(displays, sx=1, sy=1, dx=outer, dy=outer)
    metadata = transform_board(metadata, sx=1, sy=1, dx=gx, dy=gy)
    grid_box = metadata['boxes']['grid']
    boxes = {
        'game_region': (0, 0, width, height),
        'grid': grid_box,
        'mine_counter': layout['mine_counter'],
        'timer': layout['timer'],
    }
    if 'reset_button' in layout:
        boxes['reset_button'] = layout['reset_button']
    components = [box for name, box in boxes.items() if name != 'game_region']
    boxes['game_content'] = (
        min(box[0] for box in components), min(box[1] for box in components),
        max(box[2] for box in components), max(box[3] for box in components),
    )
    metadata['boxes'] = boxes
    metadata["numeric_displays"] = displays
    if numeric_appearance is not None:
        from dataclasses import asdict
        metadata["numeric_appearance"] = asdict(layout["numeric_appearance"])
    if numeric_scale != 1.0:
        metadata["numeric_scale"] = numeric_scale
    # Preserve the integer layout origin even when cell-edge metadata is present.
    metadata['grid_origin'] = (gx, gy)
    metadata['coordinate_space'] = 'game_region'
    return (image if native else image_to_pillow(image)), metadata


def _render_numeric_region(game, component, *, native, region_background, region_padding_scale,
                           numeric_typography, numeric_appearance, numeric_scale, numeric_min_ink_gap, capture_resize_factor,
                           capture_blur, style=defaults.STYLE, theme=defaults.THEME,
                           cell_size=defaults.CELL_SIZE, zoom=defaults.ZOOM,
                           microsoft_gap_ratio=defaults.MICROSOFT_GAP_RATIO,
                           rounded_gap_ratio=defaults.ROUNDED_GAP_RATIO,
                           mine_variant=defaults.MINE_VARIANT, mine_design=None, **board_options):
    """Rasterize only the bounded control neighborhood, using the same style draw.

    Grid-only appearance options are intentionally unused. Capture effects run
    on the returned local window; global contrast and resampling can differ
    from capture of a complete game region.
    """
    validate_style(style, theme)
    rows, columns = game['board'].shape
    size = effective_cell_size(cell_size, zoom)
    gaps = dict(microsoft_gap_ratio=microsoft_gap_ratio, rounded_gap_ratio=rounded_gap_ratio)
    gap = cell_gap(style, size, **gaps)
    grid_size = measure_grid(rows, columns, style, size, **gaps)
    remaining = int(np.count_nonzero(game['board'] == -1) - np.count_nonzero(game['flags']))
    elapsed = displayed_elapsed(style, game['elapsed_seconds'])
    layout = region_layout(grid_size, style, size, zoom, tile_gap=gap, remaining=remaining, elapsed=elapsed,
                           region_padding_scale=region_padding_scale, numeric_typography=numeric_typography,
                           numeric_appearance=numeric_appearance, numeric_scale=numeric_scale, numeric_min_ink_gap=numeric_min_ink_gap)
    window = numeric_render_window(layout, component, resize_factor=capture_resize_factor, blur=capture_blur)
    x0, y0, x1, y1 = window
    surface = skia.Surface(x1 - x0, y1 - y0)
    canvas = surface.getCanvas()
    canvas.translate(-x0, -y0)
    if style == 'windows7' and mine_design is not None:
        mine_variant = 'flower' if resolve_mine(style, mine_variant, design=mine_design)['design'] == 'flower' else 'classic'
    # All style drawers use logical layout coordinates, not surface dimensions.
    # Both controls are annotated, even if the other lies outside the window.
    displays = STYLES[style].draw(canvas, layout, grid_size, theme, mine_variant, game['status'],
                                  remaining, elapsed, rows, columns, region_background=region_background)
    gx, gy = layout['grid_origin']
    width, height = layout['size']
    boxes = {'game_region': (0, 0, width, height), 'grid': (gx, gy, gx + grid_size[0], gy + grid_size[1]),
             'mine_counter': layout['mine_counter'], 'timer': layout['timer']}
    if 'reset_button' in layout:
        boxes['reset_button'] = layout['reset_button']
    metadata = transform_board({'boxes': boxes, 'numeric_displays': displays, 'grid_origin': (gx, gy),
                                'style': style, 'theme': theme, 'rows': rows, 'columns': columns,
                                'source': 'synthetic', 'coordinate_space': 'numeric_region'}, dx=-x0, dy=-y0)
    metadata.update(region_size=layout['size'], render_window=window, numeric_component=component,
                    coordinate_space='numeric_region')
    image = surface.makeImageSnapshot()
    return (image if native else image_to_pillow(image)), metadata
