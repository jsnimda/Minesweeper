"""Generate a captured source screenshot for a geometry objective."""
from copy import deepcopy

from synthetic_scenes.augmentation import augment_scene
from synthetic_scenes.desktop_rendering.screenshot import _work_area
from synthetic_scenes.preparation import prepare_scene, render_prepared
from synthetic_scenes.source_rejection import SourceRejected
from synthetic_scenes.sampling.scene import sample_scene
from synthetic_scenes.sampling.legibility import apply_scene_legibility
from synthetic_scenes.sampling.utils import choose

from .sampling_config import GeometrySamplingConfig
from ..sampling.selection import select_source_mode
from ..sampling.source_policy import geometry_source_policy
from ..sampling.constants import HARD_NEGATIVE_APPLICATIONS

def effective_source_policy(config, objective):
    """Apply geometry source overrides to a copy of the shared policy."""
    if not isinstance(config, GeometrySamplingConfig):
        raise ValueError('config must be a GeometrySamplingConfig')
    if objective not in ('positive', 'negative', 'hard_negative'):
        raise ValueError('objective must be positive, negative or hard_negative')
    return geometry_source_policy(config.policy, positive=objective == "positive")


def _designate_application(rng, request, policy, applications=HARD_NEGATIVE_APPLICATIONS):
    weights = {name: policy.desktop.application_type_weights.get(name, 0) for name in applications}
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
    positive = objective in ("boundary", "interior")
    policy = effective_source_policy(config, "positive" if positive else objective)
    mode = select_source_mode(rng, config.observation, objective)
    try:
        sampled = sample_scene(rng, mode=mode, policy=policy, split=split)
    except SourceRejected as exc:
        exc.scene_mode = mode
        raise
    request = sampled['scene']
    requested = deepcopy(request)
    designated = _designate_application(rng, request, policy, config.observation.hard_negative_applications) if objective == "hard_negative" else None
    games = [(index, window['content']) for index, window in enumerate(request['windows'])
             if window['type'] == 'minesweeper']
    if len(games) != (1 if positive else 0):
        raise ValueError('sampled scene does not match the source objective')
    sampled_games = [deepcopy(game) for _, game in games]
    sampled_size = games[0][1]["appearance"]["cell_size"] if games else None
    try:
        prepared = prepare_scene(
            request,
            capture_parameters=sampled["capture"], sampling_metadata=sampled["metadata"], board_policy=policy.board,
            minimum_cell_size=policy.board.min_effective_cell_size,
            minimum_fit_size=sampled_size or 12,
            native_budget=config.standalone_image_budget,
        )
        if games:
            fitted_size = (prepared.window_plan[games[0][0]]["cell_size"] if mode == "desktop"
                           else games[0][1]["appearance"]["cell_size"])
            if fitted_size != sampled_size:
                raise SourceRejected("sampled cell size does not fit source", reason="source_fit")
    except SourceRejected as exc:
        exc.scene_mode = mode
        exc.sampled_games = sampled_games
        exc.interpolation = (sampled["capture"]["resampling"].name
                             if policy.capture.downsampling_weights is None else None)
        raise
    apply_scene_legibility(request, sampled["metadata"], (1., 1.))
    try:
        image, resolved, annotations = render_prepared(prepared, details=("scene",))
    except SourceRejected as exc:
        exc.scene_mode = mode
        exc.sampled_games = sampled_games
        exc.interpolation = (sampled["capture"]["resampling"].name
                             if policy.capture.downsampling_weights is None else None)
        raise
    native_size = image.size
    native_annotations = deepcopy(annotations)
    image, annotations = augment_scene(image, annotations, **sampled['capture'])
    provenance = {'objective': objective, 'split': split, 'scene_mode': mode,
                  'requested_scene': requested, 'fitted_scene': deepcopy(request),
                  'resolved_scene': resolved, 'sampling': sampled['metadata'],
                  'capture_parameters': sampled['capture'],
                  'observation_downsampling_weights': policy.capture.downsampling_weights,
                  'native_size': native_size,
                  'captured_size': image.size, 'native_annotations': native_annotations,
                  'capture_transform': deepcopy(annotations['augmentations'][-1]),
                  'board_ids': [board['board_id'] for board in annotations['boards']]}
    if designated is not None:
        try:
            provenance["designated_application"] = _application_bounds(
                designated, request, resolved, native_size, provenance["capture_transform"]["actual_scale"]
            )
        except SourceRejected as exc:
            exc.scene_mode = mode
            exc.sampled_games = sampled_games
            exc.interpolation = (sampled["capture"]["resampling"].name
                             if policy.capture.downsampling_weights is None else None)
            raise
    return image, annotations, provenance
