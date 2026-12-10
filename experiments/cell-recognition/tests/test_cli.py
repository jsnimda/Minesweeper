"""Headless CLI contracts; no notebook or renderer required."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from cell_recognition import cli
from cell_recognition.checkpoints import read_checkpoint
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.generation_report import GenerationReport
from cell_recognition.dataset.schema import GENERATOR_REVISION
from test_experiment import experiment_config  # noqa: F401


def parse(*args):
    return cli.build_parser().parse_args(args)


@pytest.mark.parametrize('preset,epochs', [('smoke', 2), ('development', 50)])
@pytest.mark.parametrize('model', list(cli.ARCHITECTURES))
def test_training_defaults(preset, epochs, model):
    config = cli.training_config(parse('train', '--preset', preset, '--model', model))
    assert (config.epochs, config.cosine_t_max, config.patience, config.cell_budget) == (epochs, epochs, 10, 2048)
    assert config.scheduler == 'cosine' and config.device == 'auto'
    assert config.extraction_method == ('hybrid' if model == cli.DEFAULT_MODEL else 'fractional')
    assert Path(config.run_dir) == cli.RUNS_DIR / f'{preset}_{model}_cosine'
    assert Path(config.dataset_root) == cli.DATASETS_DIR / preset


@pytest.mark.parametrize('args', [('generate', '--workers', '0'), ('generate', '--png-compression', '10'),
    ('generate', '--train', '-1'), ('validate', '--dataset-name', '../escape'),
    ('train', '--run-name', 'a/b'), ('train', '--epochs', '0'), ('train', '--cell-budget', '0'),
    ('train', '--model', 'unknown'), ('evaluate', '--limit', '0'), ('evaluate', '--evaluation-name', '..')])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_generation_forwards_preset_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    generate = Mock(return_value={'totals': {'exported_boards': 6}})
    monkeypatch.setitem(sys.modules, 'cell_recognition.dataset.generator', SimpleNamespace(generate_dataset=generate))
    cli.main(['generate', '--preset', 'development', '--dataset-name', 'custom', '--train', '3',
              '--val', '2', '--test', '1', '--workers', '2', '--no-progress'])
    destination, config = generate.call_args.args
    assert destination == tmp_path / 'custom'
    assert (config.train, config.val, config.test, config.seed, config.workers, config.progress) == (3, 2, 1, 43, 2, False)
    destination.mkdir()
    with pytest.raises(SystemExit):
        cli.main(['generate', '--dataset-name', 'custom'])
    generate.assert_called_once()


def test_validate_report_and_exit_status(completed_dataset, monkeypatch, capsys):
    root = completed_dataset[0]
    monkeypatch.setattr(cli, 'DATASETS_DIR', root.parent)
    args = ['validate', '--dataset-name', root.name, '--json']
    assert cli.main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report['valid'] and report['statistics']['boards'] == 2
    assert cli.main(['validate', '--dataset-name', 'missing']) == 1
    assert 'valid=False' in capsys.readouterr().out


def test_cli_train_resume_and_evaluate(experiment_config, tmp_path, monkeypatch, capsys):
    root = Path(experiment_config.dataset_root)
    monkeypatch.setattr(cli, 'DATASETS_DIR', root.parent)
    monkeypatch.setattr(cli, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(cli, 'EVALUATIONS_DIR', tmp_path / 'evaluations')
    # The training fixture has a valid inventory but needs a fresh generation report for evaluation.
    manifest = json.loads((root / 'dataset.json').read_text())
    config = GenerationConfig.from_dict(manifest['generation_config'])
    report = GenerationReport(config, manifest['dataset_name'], GENERATOR_REVISION, manifest['config_sha256'])
    for split in ('train', 'val', 'test'):
        for path in sorted((root / split).glob('*/annotation.json')):
            report.record(split, 1, {})
            report.accept(split, json.loads(path.read_text()))
    (root / 'generation_report.json').write_text(json.dumps(report.summary('complete')))

    args = ['train', '--dataset-name', root.name, '--run-name', 'cli-run', '--device', 'cpu']
    cli.main(args + ['--epochs', '1', '--cosine-t-max', '2', '--no-early-stopping', '--extraction-method', 'fractional'])
    last = cli.RUNS_DIR / 'cli-run' / 'last.pt'
    assert read_checkpoint(last)['epoch'] == 1
    with pytest.raises(SystemExit):
        cli.main(args)
    with pytest.raises(SystemExit):
        cli.main(args + ['--resume', '--cell-budget', '99'])
    cli.main(['train', '--run-name', 'cli-run', '--resume', '--epochs', '2'])
    state = read_checkpoint(last)
    assert state['epoch'] == 2 and state['config']['cosine_t_max'] == 2
    assert state['config']['extraction_method'] == 'fractional'
    eval_args = ['evaluate', '--dataset-name', root.name, '--run-name', 'cli-run', '--device', 'cpu', '--limit', '1']
    cli.main(eval_args)
    destination = cli.EVALUATIONS_DIR / f'cli-run_best_on_{root.name}_limit1_seed42'
    assert (destination / 'complete.json').is_file()
    cli.main(eval_args)
    assert 'Reused evaluation:' in capsys.readouterr().out
