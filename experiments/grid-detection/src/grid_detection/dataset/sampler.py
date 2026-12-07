"""Sample detection scenes with shared policies and existing fitting rules."""
from copy import deepcopy
import random

from synthetic_scenes.render import fit_standalone, plan_game_windows
from synthetic_scenes.sampling.scene import sample_scene as sample_shared_scene
from synthetic_scenes.sampling.utils import choose
from synthetic_scenes.sampling.policy import SamplingPolicy

from .sampling_config import DetectionSamplingConfig


def resolve_sampling(config=None):
    if config is None:
        return DetectionSamplingConfig()
    if isinstance(config, SamplingPolicy):
        return DetectionSamplingConfig(policy=config)
    if isinstance(config, DetectionSamplingConfig):
        return deepcopy(config)
    raise ValueError('sampling must be a DetectionSamplingConfig or SamplingPolicy')


def sample_scene(seed=42, *, sampling_metadata=None, config=None, split='train', faces=None, prepared=None):
    config = resolve_sampling(config)
    rng = random.Random(seed)
    mode = choose(rng, config.scene_mode)
    if sampling_metadata is not None:
        sampling_metadata['attempt'] = {'scene_mode': mode}
    sampled = sample_shared_scene(rng, mode=mode, policy=config.policy, split=split, faces=faces)
    request = sampled['scene']
    metadata = sampled['metadata']
    games = [w['content'] for w in request['windows'] if w['type'] == 'minesweeper']
    if sampling_metadata is not None:
        sampling_metadata.update(metadata)
        sampling_metadata['capture_parameters'] = sampled['capture']
        sampling_metadata['sampled_cell_sizes'] = [g['appearance']['cell_size'] for g in games]
        sampling_metadata['resolution_group'] = metadata.get('desktop', {}).get('resolution_category')
        if mode == 'desktop':
            sampling_metadata['attempt'].update(
                resolution_group=metadata['desktop']['resolution_category'],
                screen_width=request['screen']['width'], screen_height=request['screen']['height'],
                display_scale=request['screen']['scale'], shell=request['desktop']['shell'],
                desktop_style=request['desktop']['style'], color_scheme=request['desktop']['color_scheme'],
                cleanliness=request['cleanliness'], application_count=metadata['desktop']['application_count'])
        sampling_metadata['attempt'].update(game_count=len(games), boards=[
            {'rows': g['rows'], 'columns': g['columns'], 'appearance': deepcopy(g['appearance'])}
            for g in games])
    if mode == 'desktop':
        logical_games = {}
        kwargs = {'prepared_games': logical_games} if prepared is not None else {}
        plan = plan_game_windows(list(enumerate(games)), (request['screen']['width'], request['screen']['height']),
                                 request['desktop'], request['layout_seed'], request['screen']['scale'], **kwargs)
        if prepared is not None and plan is not None:
            indices = [i for i, w in enumerate(request['windows']) if w['type'] == 'minesweeper']
            prepared['generated_games'] = {indices[i]: game for i, game in logical_games.items()}
            prepared['window_plan'] = {indices[i]: {**entry, 'index': indices[i]} for i, entry in plan.items()}
    else:
        minimum = min(item['range'][0] for item in config.policy.board.cell_size_distribution.values())
        game = fit_standalone(games[0], mode, config.standalone_image_budget, minimum)
        if prepared is not None and game is not None:
            prepared['generated_games'] = {0: game}
    return request
