"""Detection retries effective-cell-size failures before rendering."""
from dataclasses import replace

import pytest

from grid_detection.dataset import generator
from grid_detection.dataset.sampling_config import DetectionSamplingConfig
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.source_rejection import SourceRejected


class ReachedRender(Exception):
    pass


def install_scene(monkeypatch):
    calls = []
    def sample(seed, *, sampling_metadata, prepared, **kwargs):
        calls.append(seed)
        sampling_metadata.update(capture_parameters={'resize_factor': .25}, capture={},
                                 sampled_cell_sizes=[16], games=[])
        if kwargs['config'].policy.board.min_effective_cell_size is not None and kwargs['capture_enabled']:
            raise SourceRejected('too small', reason='effective_cell_size')
        prepared['scene'] = object()
        return {'mode': 'desktop', 'screen': {'width': 100, 'height': 100, 'scale': 1},
                'desktop': {}, 'windows': [{'type': 'minesweeper', 'content': {
                    'rows': 8, 'columns': 8, 'appearance': {'cell_size': 16, 'zoom': 1}}}]}
    monkeypatch.setattr(generator, 'sample_scene', sample)
    def render(*args, **kwargs):
        raise ReachedRender
    monkeypatch.setattr(generator, 'render_prepared', render)
    return calls


def settings(minimum):
    policy = SamplingPolicy()
    return DetectionSamplingConfig(policy=replace(policy, board=replace(policy.board, min_effective_cell_size=minimum)))


def task(tmp_path, augment=True):
    excluded = tmp_path / 'excluded.json'
    excluded.write_text('[]')
    return {'split': 'train', 'index': 0, 'seed': 42, 'excluded_path': str(excluded),
            'max_attempts': 3, 'augment': augment}


def test_rejection_is_bounded_and_reported_separately(monkeypatch, tmp_path):
    calls = install_scene(monkeypatch)
    attempts = generator.AttemptCounters()
    monkeypatch.setattr(generator, 'AttemptCounters', lambda: attempts)
    with pytest.raises(RuntimeError, match='Failed to generate') as error:
        generator._generate_one(task(tmp_path), config=settings(8))
    assert len(calls) == 3
    assert isinstance(error.value.__cause__, ValueError)
    assert attempts.result()['rejection_reasons'] == {'effective_cell_size_retries': 3}
    assert attempts.result()['rejected'] == 3


@pytest.mark.parametrize('minimum,augment', [(None, True), (8, False)])
def test_disabled_constraint_or_capture_reaches_render(monkeypatch, tmp_path, minimum, augment):
    calls = install_scene(monkeypatch)
    with pytest.raises(ReachedRender):
        generator._generate_one(task(tmp_path, augment), config=settings(minimum))
    assert len(calls) == 1
