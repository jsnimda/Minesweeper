"""Notebook, API and CLI defaults and independent schedule duration."""

from dataclasses import replace
import json
import os
from pathlib import Path

import pytest
import torch

from numeric_recognition import cli
from numeric_recognition.checkpoints import read_checkpoint, save_checkpoint
from numeric_recognition.config import TrainingConfig, preset as training_preset
from numeric_recognition.dataset.generation_config import preset as generation_preset
from numeric_recognition.experiment import fit
from test_training_data import write_dataset


def notebook_config(name, index, preset, project):
    # Execute the actual editable configuration cell, not a copied dictionary.
    nb = json.loads((cli.PROJECT_ROOT / 'notebooks' / name).read_text())
    source = ''.join(nb['cells'][index]['source']).replace('PRESET = "smoke"', f'PRESET = {preset!r}')
    from numeric_recognition.dataset.generation_config import GenerationConfig, default_sampling_policy, SPLITS
    namespace = dict(TrainingConfig=TrainingConfig, GenerationConfig=GenerationConfig,
                     default_sampling_policy=default_sampling_policy, replace=replace, os=os, Path=Path,
                     json=json, PROJECT=project, DATASETS=project / 'datasets', SPLITS=SPLITS,
                     SPLIT_NAMES=dict.fromkeys(SPLITS, ''), show_table=lambda *a, **kw: None)
    exec(compile(source, name, 'exec'), namespace)
    return namespace['config']


@pytest.mark.parametrize('name', ['smoke', 'development', 'extended', 'evaluation_only'])
def test_generation_defaults(name):
    args = cli.build_parser().parse_args(['generate', '--preset', name])
    expected = generation_preset(name).to_dict()
    assert cli.generation_config(args).to_dict() == expected
    assert notebook_config('01_generate_dataset.ipynb', 3, name, cli.PROJECT_ROOT).to_dict() == expected
    assert expected['seed'] == {'smoke': 42, 'development': 43, 'extended': 45, 'evaluation_only': 44}[name]
    assert expected['workers'] == (os.process_cpu_count() or 1)
    assert expected['min_ink_gap'] == 2.


@pytest.mark.parametrize('name', ['smoke', 'development'])
def test_training_defaults(name):
    args = cli.build_parser().parse_args(['train', '--preset', name])
    expected = training_preset(name, cli.DATASETS_DIR / name, cli.RUNS_DIR / name)
    assert cli.training_config(args) == expected
    assert notebook_config('02_train.ipynb', 4, name, cli.PROJECT_ROOT) == expected
    assert expected.cosine_t_max == expected.epochs


def test_cli_overrides():
    parser = cli.build_parser()
    args = parser.parse_args(['generate', '--preset', 'development', '--train', '60000',
                              '--val', '6000', '--test', '6000', '--workers', '1',
                              '--min-ink-gap', '1', '--no-progress'])
    cfg = cli.generation_config(args)
    assert (cfg.train, cfg.val, cfg.test, cfg.seed, cfg.workers, cfg.progress) == (60000, 6000, 6000, 43, 1, False)
    assert cfg.min_ink_gap == 1.
    cfg = cli.training_config(parser.parse_args(['train', '--preset', 'development', '--epochs', '150']))
    assert (cfg.epochs, cfg.cosine_t_max) == (150, 100)
    cfg = cli.training_config(parser.parse_args(['train', '--epochs', '10', '--cosine-t-max', '5']))
    assert (cfg.epochs, cfg.cosine_t_max) == (10, 5)
    with pytest.raises(SystemExit):
        parser.parse_args(['generate', '--dataset-name', '../data'])
    assert generation_preset('evaluation').to_dict() == generation_preset('evaluation_only').to_dict()


@pytest.mark.parametrize('legacy', [False, True])
def test_extend_completed_run(tmp_path, legacy, monkeypatch):
    # A fixed two-epoch schedule must yield identical weights whether or not
    # the four-epoch run is split across a completed checkpoint boundary.
    cfg = training_preset('smoke', tmp_path / 'data', tmp_path / 'runs' / 'smoke',
                          device='cpu', batch_size=2)
    write_dataset(Path(cfg.dataset_root))
    full = replace(cfg, run_dir=str(tmp_path / 'full'), epochs=4)
    fit(full, progress=False)
    fit(cfg, progress=False)
    if legacy:
        for name in ('best.pt', 'last.pt'):
            path = Path(cfg.run_dir) / name
            checkpoint = read_checkpoint(path)
            settings = checkpoint['config']
            settings['min_learning_rate'] = settings.pop('cosine_eta_min')
            settings.pop('cosine_t_max')
            save_checkpoint(path, checkpoint)
        (Path(cfg.run_dir) / 'config.json').write_text(json.dumps(settings))
        assert TrainingConfig.from_dict(read_checkpoint(Path(cfg.run_dir) / 'last.pt')['config']) == cfg
    monkeypatch.setattr(cli, 'RUNS_DIR', tmp_path / 'runs')
    args = cli.build_parser().parse_args(['train', '--resume', '--epochs', '4'])
    extended = cli.training_config(args)
    assert extended == replace(cfg, epochs=4)
    result = fit(extended, resume=True, progress=False)
    assert result['epochs_completed'] == 4 and result['planned_updates'] == 12
    a = read_checkpoint(Path(full.run_dir) / 'last.pt')
    b = read_checkpoint(Path(cfg.run_dir) / 'last.pt')
    assert a['scheduler_state'] == b['scheduler_state']
    assert b['scheduler_state']['total_updates'] == 6
    assert b['scheduler_state']['completed_updates'] == 12
    assert b['history'][-1]['train']['first_learning_rate'] == cfg.cosine_eta_min
    for name in a['model_state']:
        torch.testing.assert_close(a['model_state'][name], b['model_state'][name], rtol=0, atol=0)
    assert fit(extended, resume=True, progress=False) == result
    with pytest.raises(ValueError, match='same training configuration'):
        fit(replace(extended, cosine_t_max=4), resume=True, progress=False)


def test_invalid_schedule_duration(tmp_path):
    for duration in (0, -1, True, 1.5):
        with pytest.raises(ValueError, match='cosine_t_max'):
            training_preset('smoke', tmp_path / 'data', tmp_path / 'run', cosine_t_max=duration)


def test_cli_generation_dispatch(tmp_path, monkeypatch):
    from numeric_recognition.dataset import generator
    from synthetic_scenes.assets.fonts import google
    calls = []
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    monkeypatch.setattr(google, 'download', lambda: calls.append('fonts'))
    def generate(path, config):
        calls.append((path, config))
        return path / 'dataset.json'
    monkeypatch.setattr(generator, 'generate_dataset', generate)
    assert cli.main(['generate', '--preset', 'evaluation_only', '--workers', '1', '--no-progress']) == 0
    assert calls[0] == 'fonts'
    path, config = calls[1]
    assert path == tmp_path / 'evaluation_only'
    assert (config.train, config.val, config.test, config.seed) == (0, 0, 6000, 44)
