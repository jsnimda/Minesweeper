"""Shared appearance, split and font settings reach geometry workers."""
from dataclasses import asdict
import random

import pytest

from grid_geometry.dataset.sampler import _game
from grid_geometry.dataset.sampling_config import GenerationConfig
from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.generation import worker_pool


STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def _sample(task, *, config, faces):
    game, kind = _game(random.Random(task['index']), 'complete', 12., (384, 384),
                       game_zoom=config['game_zoom'], appearance_policy=config['appearance'],
                       split=task['split'], faces=faces)
    return task['split'], game, kind


@pytest.mark.parametrize('style', STYLES)
def test_spawned_workers_receive_policy_and_split_fonts(style):
    config = asdict(GenerationConfig(appearance={'board_style_weights': {style: 1},
        'font_category_weights': {'sans_serif': 1},
        'font_pool_weights': {'validation': {'validation': 1}, 'test': {'test': 1}},
        'overrides': {'palette_override': {'mine_body': '#123456'}}}))
    faces = {family: (False, True) for pool in FONT_FAMILIES.values()
             for families in pool.values() for family in families}
    tasks = [{'split': split, 'index': i} for i, split in enumerate(('val', 'test'))]
    def collect(workers):
        with worker_pool(workers, _sample, config=config, faces=faces) as run:
            with run(tasks, split='probe', count=len(tasks), unit='game', progress=False) as results:
                return list(results)
    sequential = collect(1)
    assert collect(2) == sequential
    for split, game, _ in sequential:
        pool = 'validation' if split == 'val' else 'test'
        appearance = game['appearance']
        assert appearance['style'] == style and appearance['palette_override']['mine_body'] == '#123456'
        assert appearance['font_family'] in FONT_FAMILIES[pool]['sans_serif']
        assert appearance['bold'] in faces[appearance['font_family']]
