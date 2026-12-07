"""Generate a captured source screenshot for a geometry objective."""
from copy import deepcopy
from dataclasses import replace

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.desktop_rendering.screenshot import _work_area
from synthetic_scenes.render import fit_standalone, plan_game_windows, render_scene
from synthetic_scenes.sampling.scene import sample_scene
from synthetic_scenes.sampling.effective_cell_size import meets_minimum_effective_cell_size
from synthetic_scenes.sampling.utils import choose

from .sampling_config import GeometrySamplingConfig
from .source_rejection import SourceRejected

HARD_NEGATIVE_APPLICATIONS = ('spreadsheet', 'sudoku', 'other_puzzle')


def choose_negative_objective(rng):
    """Choose the conditional negative objective once per example."""
    return choose(rng, {'negative': 1, 'hard_negative': 1})


def effective_source_policy(config, objective):
    """Override only board count; keep the supplied shared distributions."""
    if not isinstance(config, GeometrySamplingConfig):
        raise ValueError('config must be a GeometrySamplingConfig')
    if objective not in ('positive', 'negative', 'hard_negative'):
        raise ValueError('objective must be positive, negative or hard_negative')
    count = 1 if objective == 'positive' else 0
    return replace(config.policy, board=replace(config.policy.board, board_count_weights={count: 1}))


def _designate_application(rng, request, policy):
    weights = {name: policy.desktop.application_type_weights.get(name, 0) for name in HARD_NEGATIVE_APPLICATIONS}
    if not any(weights.values()):
        raise ValueError('hard negative is infeasible: no supported application has positive weight')
    kind = choose(rng, weights)
    windows = request['windows']
    index = next((i for i, window in enumerate(windows) if window['type'] == kind), None)
    if index is None:
        window = {'type': kind, 'seed': rng.getrandbits(64)}
        modification = 'inserted'
    else:
        window = windows.pop(index)
        modification = 'moved_to_front' if index != len(windows) else 'already_front'
    windows.append(window)
    return {'type': kind, 'seed': window['seed'], 'window_index': len(windows) - 1,
            'original_window_index': index, 'modification': modification}


def _application_bounds(designated, request, resolved, native_size, capture_scale):
    layout = next(item for item in resolved['layout'] if item['index'] == designated['window_index'])
    x, y = layout['position']
    width, height = layout['window_size']
    bounds = (x, y, x + width, y + height)
    work = _work_area(native_size, request['desktop'], request['screen']['scale'])
    visible = (max(0, work[0], bounds[0]), max(0, work[1], bounds[1]),
               min(native_size[0], work[2], bounds[2]), min(native_size[1], work[3], bounds[3]))
    if visible[0] >= visible[2] or visible[1] >= visible[3]:
        raise SourceRejected('designated hard-negative application is not visible')
    sx, sy = capture_scale
    return {**designated, 'native_bounds': bounds, 'native_visible_bounds': visible,
            'captured_bounds': (bounds[0]*sx, bounds[1]*sy, bounds[2]*sx, bounds[3]*sy),
            'captured_visible_bounds': (visible[0]*sx, visible[1]*sy, visible[2]*sx, visible[3]*sy)}


def generate_source(rng, *, split, config, objective):
    """Return captured image, transformed annotations, and source provenance.

    Placement errors propagate so the caller can decide whether to retry.
    """
    policy = effective_source_policy(config, objective)
    mode = choose(rng, config.scene_mode) if objective == 'positive' else 'desktop'
    sampled = sample_scene(rng, mode=mode, policy=policy, split=split)
    request = sampled['scene']
    requested = deepcopy(request)
    designated = _designate_application(rng, request, policy) if objective == 'hard_negative' else None
    games = [(index, window['content']) for index, window in enumerate(request['windows'])
             if window['type'] == 'minesweeper']
    if len(games) != (1 if objective == 'positive' else 0):
        raise ValueError('sampled scene does not match the source objective')
    prepared = {}
    if mode == 'desktop':
        logical_games = {}
        plan = plan_game_windows(games, (request['screen']['width'], request['screen']['height']),
                                 request['desktop'], request['layout_seed'], request['screen']['scale'],
                                 prepared_games=logical_games)
        if plan is not None:
            prepared = {'generated_games': logical_games, 'window_plan': plan}
    else:
        minimum = min(item['range'][0] for item in policy.board.cell_size_distribution.values())
        game = fit_standalone(games[0][1], mode, config.standalone_image_budget, minimum)
        if game is not None:
            prepared['generated_games'] = {games[0][0]: game}
    if not meets_minimum_effective_cell_size(request, policy.board.min_effective_cell_size,
            window_plan=prepared.get('window_plan'), resize_factor=sampled['capture']['resize_factor']):
        raise SourceRejected('effective cell size below minimum', reason='effective_cell_size')
    image, resolved, annotations = render_scene(request, details=('scene',), **prepared)
    native_size = image.size
    native_annotations = deepcopy(annotations)
    image, annotations = augment_scene(image, annotations, **sampled['capture'])
    provenance = {'objective': objective, 'split': split, 'scene_mode': mode,
                  'requested_scene': requested, 'fitted_scene': deepcopy(request),
                  'resolved_scene': resolved, 'sampling': sampled['metadata'],
                  'capture_parameters': sampled['capture'], 'native_size': native_size,
                  'captured_size': image.size, 'native_annotations': native_annotations,
                  'capture_transform': deepcopy(annotations['augmentations'][-1]),
                  'board_ids': [board['board_id'] for board in annotations['boards']]}
    if designated is not None:
        provenance['designated_application'] = _application_bounds(
            designated, request, resolved, native_size, provenance['capture_transform']['actual_scale'])
    return image, annotations, provenance
