"""Shared policies and split-specific faces reach detection workers."""
import random
import pytest
from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.generation import worker_pool
from synthetic_scenes.sampling_next.scene import sample_game_content
from synthetic_scenes.sampling_next.policy import SamplingPolicy
from synthetic_scenes.sampling_next.policies.appearance.policy import AppearancePolicy
from synthetic_scenes.sampling_next.policies.appearance.style import StylePolicy
from synthetic_scenes.sampling_next.policies.appearance.font import FontPolicy

STYLES = ('classic', 'windows7', 'microsoft', 'google', 'flat', 'rounded')


def _sample(task, *, policy, faces):
    game = sample_game_content(random.Random(task['index']), policy=policy, board_count=1,
                               split=task['split'], faces=faces)
    return task['split'], game


@pytest.mark.parametrize('style', STYLES)
def test_spawned_workers_receive_policy_and_split_fonts(style):
    policy = SamplingPolicy(appearance=AppearancePolicy(
        style=StylePolicy(appearance_mode_weights={'mixed': 1}, board_style_weights={style: 1}),
        font=FontPolicy(font_category_weights={'sans_serif': 1})))
    faces = {family: (False, True) for pool in FONT_FAMILIES.values()
             for families in pool.values() for family in families}
    tasks = [{'split': split, 'index': i} for i, split in enumerate(('val', 'test'))]
    def collect(workers):
        with worker_pool(workers, _sample, policy=policy, faces=faces) as run:
            with run(tasks, split='probe', count=len(tasks), unit='game', progress=False) as results:
                return list(results)
    sequential = collect(1)
    assert collect(2) == sequential
    for split, game in sequential:
        appearance = game['content']['appearance']
        assert appearance['style'] == style
        assert appearance['font_family'] in FONT_FAMILIES['validation' if split == 'val' else 'test']['sans_serif']
        assert appearance['bold'] in faces[appearance['font_family']]
