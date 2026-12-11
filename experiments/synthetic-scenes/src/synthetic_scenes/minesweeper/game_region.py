"""Compose style-specific panels and grid-local annotations using Skia."""
import numpy as np
import skia
from pydantic import TypeAdapter

from .palette import RGB

from ..coordinates import transform_board, transform_numeric_displays
from ..image_conversion import image_to_pillow
from .defaults import REGION_BACKGROUND_DEFAULTS
from .drawing import color
from .geometry import displayed_elapsed, region_layout, validate_region_padding_scale
from .regions import STYLES
from .renderer import render_board


def render_game_region(game, *, native=False, region_background=None, region_padding_scale=None, numeric_typography=None, numeric_appearance=None, numeric_scale=1.0, **board_options):
    """Render a game panel (excluding OS chrome) and region-local annotations."""
    if region_padding_scale is not None:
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
                           region_padding_scale=region_padding_scale, numeric_typography=numeric_typography, numeric_appearance=numeric_appearance, numeric_scale=numeric_scale)
    width, height = layout['size']
    gx, gy = layout['grid_origin']
    # Draw flush styles at native coordinates before adding exterior padding.
    # This keeps antialiased controls identical regardless of the canvas offset.
    compose_padding = style in ("google", "flat") and region_padding_scale is not None
    draw_layout = layout
    if compose_padding:
        draw_layout = region_layout(grid_size, style, parameters['cell_size'], parameters['zoom'],
                                    tile_gap=parameters['gap'], remaining=remaining, elapsed=elapsed,
                                    numeric_typography=numeric_typography, numeric_appearance=numeric_appearance, numeric_scale=numeric_scale)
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
