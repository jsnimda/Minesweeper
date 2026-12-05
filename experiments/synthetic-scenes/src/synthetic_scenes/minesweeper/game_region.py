"""Compose style-specific panels and grid-local annotations using Skia."""
import numpy as np
import skia
from pydantic import TypeAdapter

from .palette import RGB

from ..coordinates import transform_board
from ..image_conversion import image_to_pillow
from .defaults import REGION_PADDING_SCALE
from .geometry import displayed_elapsed, region_layout, validate_region_padding_scale
from .regions import STYLES
from .renderer import render_board


def render_game_region(game, *, native=False, region_background=None, region_padding_scale=REGION_PADDING_SCALE, **board_options):
    """Render a game panel (excluding OS chrome) and region-local annotations."""
    validate_region_padding_scale(region_padding_scale)
    if region_background is not None:
        region_background = TypeAdapter(RGB).validate_python(region_background)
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
                           region_padding_scale=region_padding_scale)
    width, height = layout['size']
    gx, gy = layout['grid_origin']
    surface = skia.Surface(width, height)
    canvas = surface.getCanvas()
    draw_options = {"grid": grid} if style == "microsoft" else {}
    if region_background is not None:
        draw_options["region_background"] = region_background
    STYLES[style].draw(canvas, layout, grid_size, metadata['theme'],
                       parameters['mine_variant'], game['status'], remaining, elapsed,
                       metadata['rows'], metadata['columns'], **draw_options)
    if style != "microsoft":
        canvas.drawImage(grid, gx, gy)
    metadata = transform_board(metadata, sx=1, sy=1, dx=gx, dy=gy)
    boxes = {
        'game_region': (0, 0, width, height),
        'grid': metadata['boxes']['grid'],
        'mine_counter': layout['mine_counter'],
        'timer': layout['timer'],
    }
    if 'reset_button' in layout:
        boxes['reset_button'] = layout['reset_button']
    metadata['boxes'] = boxes
    # Preserve the integer layout origin even when cell-edge metadata is present.
    metadata['grid_origin'] = (gx, gy)
    metadata['coordinate_space'] = 'game_region'
    image = surface.makeImageSnapshot()
    return (image if native else image_to_pillow(image)), metadata
