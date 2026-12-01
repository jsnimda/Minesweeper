"""Compose style-specific panels and grid-local annotations using Skia."""
import numpy as np
import skia
from pydantic import TypeAdapter

from .palette import RGB

from ..image_conversion import image_to_pillow
from .geometry import region_layout, validate_region_padding_scale
from .regions import STYLES
from .renderer import render_board


def render_game_region(game, *, native=False, region_background=None, region_padding_scale=1.0, **board_options):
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
    elapsed = max(0, int(game['elapsed_seconds']))
    if style not in ('classic', 'microsoft', 'flat', 'rounded'):
        elapsed = min(999, elapsed)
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
    boxes = {'game_region': (0, 0, width, height),
             'grid': (gx, gy, gx+grid.width(), gy+grid.height()),
             'mine_counter': layout['mine_counter'], 'timer': layout['timer']}
    if 'reset_button' in layout:
        boxes['reset_button'] = layout['reset_button']
    metadata['boxes'] = boxes
    metadata['grid_origin'] = (gx, gy)
    if 'cell_boxes' in metadata:
        metadata['x_edges'] = [v+gx for v in metadata['x_edges']]
        metadata['y_edges'] = [v+gy for v in metadata['y_edges']]
        metadata['cell_boxes'] = [[(x+gx,y+gy,r+gx,b+gy) for x,y,r,b in row]
                                  for row in metadata['cell_boxes']]
    metadata['coordinate_space'] = 'game_region'
    image = surface.makeImageSnapshot()
    return (image if native else image_to_pillow(image)), metadata
