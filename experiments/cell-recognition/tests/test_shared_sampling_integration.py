"""Split-specific shared appearance settings survive spawned worker setup."""
from dataclasses import asdict
import json

import pytest

from cell_recognition.dataset.sampler import sample_request
from cell_recognition.dataset.sampling_config import SamplingConfig, STYLES
from synthetic_scenes.assets.fonts.google import FONT_FAMILIES
from synthetic_scenes.generation import worker_pool


def _sample(task, *, config, faces):
    return asdict(sample_request(config, task['split'], task['index'], 0, faces=faces))


@pytest.mark.parametrize('style', STYLES)
def test_shared_appearance_and_held_out_faces_reach_spawned_workers(style):
    config = SamplingConfig(train=0, val=1, test=1, appearance={
        'board_style_weights': {style: 1}, 'font_category_weights': {'sans_serif': 1},
        'font_pool_weights': {'validation': {'validation': 1}, 'test': {'test': 1}},
        'overrides': {'font_scale': .7, 'palette_override': {'mine_body': '#123456'}},
    })
    faces = {family: (False, True) for pool in FONT_FAMILIES.values()
             for families in pool.values() for family in families}
    tasks = [{'split': split, 'index': 0} for split in ('val', 'test')]

    def collect(workers):
        with worker_pool(workers, _sample, config=config, faces=faces) as run:
            with run(tasks, split='probe', count=2, unit='board', progress=False) as results:
                return list(results)

    sequential = collect(1)
    assert collect(2) == sequential
    assert json.loads(json.dumps(config.to_dict())) == json.loads(json.dumps(SamplingConfig.from_dict(
        json.loads(json.dumps(config.to_dict()))).to_dict()))
    for split, request in zip(('validation', 'test'), sequential, strict=True):
        appearance = request['appearance']
        assert request['style'] == style and appearance['font_scale'] == .7
        assert appearance['palette_override']['mine_body'] == '#123456'
        assert appearance['font_family'] in FONT_FAMILIES[split]['sans_serif']
        assert appearance['bold'] in faces[appearance['font_family']]


def test_concrete_held_out_font_cannot_be_used_for_training():
    family = next(iter(FONT_FAMILIES['validation']['sans_serif']))
    config = SamplingConfig(train=1, val=1, test=0, appearance={
        'font_pool_weights': {'validation': {'validation': 1}},
        'overrides': {'font_family': family, 'bold': False},
    })
    faces = {family: (False,)}
    with pytest.raises(ValueError, match='outside'):
        sample_request(config, 'train', 0, 0, faces=faces)
    request = sample_request(config, 'val', 0, 0, faces=faces)
    assert request.appearance['font_family'] == family and request.appearance['bold'] is False
