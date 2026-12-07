import pytest

from grid_detection import benchmark as module
from grid_detection.dataset.generator import generate_dataset
from synthetic_scenes.sampling.policy import SamplingPolicy
from synthetic_scenes.sampling.policies.board import BoardPolicy


@pytest.mark.parametrize('mode', ['render', 'encode', 'export'])
def test_benchmark_propagates_sampling_and_prepares_assets_once(monkeypatch, mode):
    calls = []
    fonts = {'supported_bold': {'Example': (False,)}}
    monkeypatch.setattr(module, 'prepare_assets', lambda policy: calls.append(('assets', policy)) or {})
    monkeypatch.setattr(module, 'prepare_fonts', lambda policy, splits, **kwargs: calls.append(('fonts', policy, splits, kwargs)) or fonts)

    def fake_run(*args, **kwargs):
        calls.append(('run', kwargs))
        return {'train': {'counts': {'scenes': 1, 'pixels': 1}}}

    monkeypatch.setattr(module, 'run_splits', fake_run)
    monkeypatch.setattr(module, 'generate_dataset', fake_run)
    result = module.benchmark(mode=mode, scenes=1, progress=False, png_encoder='fpng',
                              sampling=SamplingPolicy(board=BoardPolicy(board_count_weights={0: 1})))
    run = next(call[1] for call in calls if call[0] == 'run')
    assert run['png_encoder'] == result['png_encoder'] == 'fpng'
    assert run['sampling'].policy.board.board_count_weights == {0: 1}
    if mode == 'export':
        assert [call[0] for call in calls] == ['run']
        assert not result['assets_prepared_before_timing']
    else:
        assert [call[0] for call in calls] == ['assets', 'fonts', 'run']
        assert calls[1][2] == ['train']
        assert calls[1][3] == {'desktop': True}
        assert run['fonts'] is fonts
        assert result['assets_prepared_before_timing']


@pytest.mark.parametrize('index', range(7))
def test_generation_parameters_reject_booleans(index):
    values = [1, 1, 0, 42, 1, 1, 20]
    values[index] = True
    with pytest.raises(ValueError):
        generate_dataset('unused', train=values[0], val=values[1], test=values[2],
                         seed=values[3], workers=values[4], png_compression=values[5],
                         max_attempts=values[6])


def test_run_splits_passes_encoder_to_worker_tasks(monkeypatch):
    from contextlib import contextmanager
    from grid_detection.dataset import generator

    @contextmanager
    def pool(*args, **kwargs):
        @contextmanager
        def collect(tasks, **kwargs):
            task = next(tasks)
            assert task['png_encoder'] == 'fpng'
            assert task['png_compression'] == 4
            raise RuntimeError('task inspected')
            yield
        yield collect

    monkeypatch.setattr(generator, 'worker_pool', pool)
    with pytest.raises(RuntimeError, match='task inspected'):
        generator.run_splits([('train', 1)], seed=42, workers=1, png_compression=4,
                             png_encoder='fpng', augment=False, max_attempts=1,
                             scene_details=False, progress=False, mode='encode',
                             assets={}, fonts={'supported_bold': {}})
