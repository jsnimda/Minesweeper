"""Sample detection scenes with shared policies and existing fitting rules."""
from synthetic_scenes.sampling.constants.board import MIN_NATIVE_SIZE
from copy import deepcopy
import random

from synthetic_scenes.preparation import prepare_scene
from synthetic_scenes.sampling.scene import sample_scene as sample_shared_scene
from synthetic_scenes.sampling.utils import choose
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.legibility import apply_scene_legibility

from .sampling_config import DetectionSamplingConfig


def resolve_sampling(config=None):
    if config is None:
        return DetectionSamplingConfig()
    if isinstance(config, SamplingPolicy):
        return DetectionSamplingConfig(policy=config)
    if isinstance(config, DetectionSamplingConfig):
        return deepcopy(config)
    raise ValueError('sampling must be a DetectionSamplingConfig or SamplingPolicy')


def sample_scene(seed=42, *, sampling_metadata=None, config=None, split='train', faces=None, prepared=None, capture_enabled=True):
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
    minimum = MIN_NATIVE_SIZE
    if prepared is not None:
        prepared['request'] = request
    result = prepare_scene(request, capture_parameters=sampled['capture'],
                           minimum_cell_size=config.policy.board.min_effective_cell_size,
                           minimum_fit_size=minimum, native_budget=config.standalone_image_budget,
                           capture_enabled=capture_enabled, sampling_metadata=metadata)
    apply_scene_legibility(request, metadata, result.actual_scale)
    if prepared is not None:
        prepared['scene'] = result
    return request
