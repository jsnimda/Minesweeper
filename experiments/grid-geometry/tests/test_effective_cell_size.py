"""Geometry source preflight and worker retry accounting."""
from dataclasses import replace

import pytest
from PIL import Image

from grid_geometry.dataset import generator, source
from grid_geometry.dataset.sampling_config import GenerationConfig, GeometrySamplingConfig
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes import preparation


class ReachedRender(Exception):
    pass


def install_scene(monkeypatch):
    calls = []
    def sample(rng, *, mode, policy, split):
        calls.append(mode)
        request = {'mode': 'desktop', 'screen': {'width': 100, 'height': 100, 'scale': 1},
                   'desktop': {}, 'layout_seed': 1,
                   'windows': [{'type': 'minesweeper', 'content': {
                       'rows': 8, 'columns': 8, 'appearance': {'cell_size': 16, 'zoom': 1}}}]}
        return {'scene': request, 'capture': {'resize_factor': .25, 'resampling': Image.Resampling.LANCZOS,
                            'blur': 0., 'brightness': 1., 'contrast': 1., 'jpeg_quality': None}, 'metadata': {}}
    def plan(games, size, desktop, seed, scale, **kwargs):
        return {0: {'cell_size': 16}}
    def render(*args, **kwargs):
        raise ReachedRender
    monkeypatch.setattr(source, 'sample_scene', sample)
    monkeypatch.setattr(preparation, 'plan_game_windows', plan)
    monkeypatch.setattr(source, 'render_prepared', render)
    return calls


def settings(minimum):
    policy = SamplingPolicy()
    policy = replace(policy, board=replace(policy.board, min_effective_cell_size=minimum))
    sampling = GeometrySamplingConfig(policy=policy, scene_mode={'desktop': 1}, negative_fraction=0)
    return GenerationConfig(sampling=sampling, max_attempts=3)


def task(tmp_path):
    excluded = tmp_path / 'excluded.json'
    excluded.write_text('[]')
    return {'root': str(tmp_path), 'split': 'train', 'index': 0, 'excluded_path': str(excluded)}


def test_rejection_is_bounded_and_reported_separately(monkeypatch, tmp_path):
    calls = install_scene(monkeypatch)
    attempts = generator.AttemptCounters()
    monkeypatch.setattr(generator, 'AttemptCounters', lambda: attempts)
    with pytest.raises(RuntimeError, match='after 3 attempts') as error:
        generator._generate_one(task(tmp_path), config=settings(8))
    assert calls == ['desktop'] * 3
    assert isinstance(error.value.__cause__, source.SourceRejected)
    assert error.value.__cause__.reason == 'effective_cell_size'
    assert attempts.result()['rejection_reasons'] == {'effective_cell_size': 3}
    assert attempts.result()['rejected'] == 3


def test_disabled_constraint_reaches_render(monkeypatch, tmp_path):
    calls = install_scene(monkeypatch)
    with pytest.raises(ReachedRender):
        generator._generate_one(task(tmp_path), config=settings(None))
    assert calls == ['desktop']
