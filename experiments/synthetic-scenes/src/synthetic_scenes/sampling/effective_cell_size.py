"""Geometry-only preflight for post-capture cell dimensions."""
from synthetic_scenes.image_geometry import capture_size, capture_scale
from synthetic_scenes.minesweeper import defaults
from synthetic_scenes.minesweeper.geometry import effective_cell_size
from synthetic_scenes.render import _drawing_scale, measure_content


def meets_minimum_effective_cell_size(request, minimum, *, window_plan=None, resize_factor=1.0, native_size=None):
    """Check all fitted boards using the exact per-axis capture resize scales."""
    if minimum is None:
        return True
    games = [(i, window['content']) for i, window in enumerate(request['windows'])
             if window['type'] == 'minesweeper']
    if not games:
        return True
    mode = request['mode']
    scale = request['screen'].get('scale', 1.0) if mode == 'desktop' else 1.0
    if native_size is not None:
        native = native_size
    elif mode == 'desktop':
        native = (request['screen']['width'], request['screen']['height'])
    else:
        game = games[0][1]
        native = measure_content(game, game['appearance'].get('cell_size', defaults.CELL_SIZE), mode)
    scales = capture_scale(native, capture_size(native, resize_factor))
    for index, game in games:
        appearance = game['appearance']
        cell = (window_plan[index]['cell_size'] if mode == 'desktop'
                else appearance.get('cell_size', defaults.CELL_SIZE))
        size = effective_cell_size(cell, _drawing_scale(appearance.get('zoom', defaults.ZOOM), scale))
        if any(size * axis_scale < minimum for axis_scale in scales):
            return False
    return True
