"""Attempt-local scene fitting and rendering for dataset generation."""
from dataclasses import dataclass
import math

from .image_geometry import capture_scale, capture_size, within_image_budget
from .minesweeper import defaults
from .render import PlacementError, _counter, fit_standalone, measure_content, plan_game_windows, render_scene
from .sampling.effective_cell_size import meets_minimum_effective_cell_size
from .source_rejection import SourceRejected


@dataclass
class PreparedScene:
    specification: dict
    generated_games: dict | None
    window_plan: dict | None
    native_size: tuple
    captured_size: tuple
    capture_parameters: dict
    actual_scale: tuple


def prepare_scene(specification, *, capture_parameters, minimum_cell_size, minimum_fit_size,
                  native_budget, captured_budget=None, capture_enabled=True, sampling_metadata=None, board_policy=None):
    """Fit a sampled scene and reject expected infeasibility before rendering pixels.

    The specification is fitted in place, matching the existing dataset workflows.
    Capture parameters remain the sampled values even when capture is disabled.
    """
    mode = specification['mode']
    games = [(i, window['content']) for i, window in enumerate(specification['windows'])
             if window['type'] == 'minesweeper']
    factor = capture_parameters['resize_factor'] if capture_enabled else 1.0
    generated = None
    plan = None
    try:
        if mode == 'desktop':
            native = (specification['screen']['width'], specification['screen']['height'])
            generated = {}
            plan = plan_game_windows(games, native, specification['desktop'],
                                     specification['layout_seed'], specification['screen']['scale'],
                                     prepared_games=generated)
        else:
            index, game_spec = games[0]
            game = fit_standalone(game_spec, mode, native_budget, minimum_fit_size)
            if game is not None:
                generated = {index: game}
            def measure():
                cell = game_spec['appearance'].get('cell_size', defaults.CELL_SIZE)
                if game is None:
                    return measure_content(game_spec, cell, mode)
                return measure_content(game_spec, cell, mode, remaining=_counter(game),
                                       elapsed=game['elapsed_seconds'])
            native = measure()
            if captured_budget is not None and not within_image_budget(capture_size(native, factor), captured_budget):
                dimension = math.floor((captured_budget['max_dimension'] - .5) / factor)
                area = math.floor(((math.sqrt(captured_budget['max_pixels']) - .5) / factor) ** 2)
                if dimension < 1 or area < 1:
                    raise PlacementError('Capture cannot fit the source budget')
                fitted_budget = {'max_dimension': min(dimension, native_budget['max_dimension']),
                                 'max_pixels': min(area, native_budget['max_pixels'])}
                if game is None:
                    fit_standalone(game_spec, mode, fitted_budget, minimum_fit_size)
                else:
                    fit_standalone(game_spec, mode, fitted_budget, minimum_fit_size, generated_game=game)
                native = measure()
    except PlacementError as exc:
        raise SourceRejected(str(exc), reason='placement') from exc
    captured = capture_size(native, factor)
    if mode != 'desktop' and (not within_image_budget(native, native_budget) or
                              (captured_budget is not None and not within_image_budget(captured, captured_budget))):
        raise SourceRejected('Measured source exceeds the image budget', reason='source_budget')
    if sampling_metadata is not None:
        from .sampling.board import resolution_cap
        from .sampling.legibility import validate_fitted_size

        display = specification.get("screen", {}).get("scale", 1.)
        for (index, game), sampled in zip(games, sampling_metadata["games"], strict=True):
            appearance = game["appearance"]
            logical = plan[index]["cell_size"] if plan is not None else appearance["cell_size"]
            validate_fitted_size(appearance, logical, sampled.get("minimum_glyph_height"),
                                 cap=resolution_cap(game["rows"], game["columns"], policy=board_policy),
                                 board_policy=board_policy, display_scale=display)
    if not meets_minimum_effective_cell_size(specification, minimum_cell_size, window_plan=plan,
                                             native_size=native, resize_factor=factor):
        raise SourceRejected('Effective cell size is below the minimum', reason='effective_cell_size')
    return PreparedScene(specification, generated, plan, native, captured, capture_parameters,
                         capture_scale(native, captured))


def render_prepared(prepared, *, details=(), wallpaper_assets=None):
    """Render a prepared scene without applying capture augmentation."""
    try:
        return render_scene(prepared.specification, details=details, wallpaper_assets=wallpaper_assets,
                            generated_games=prepared.generated_games, window_plan=prepared.window_plan)
    except PlacementError as exc:
        raise SourceRejected(str(exc), reason='placement') from exc
