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


@pytest.mark.parametrize('preset,epochs,patience', [('smoke', 2, 10), ('development', 100, 20)])
@pytest.mark.parametrize('model', list(cli.ARCHITECTURES))
def test_training_defaults(preset, epochs, patience, model):
    config = cli.training_config(parse('train', '--preset', preset, '--model', model))
    assert (config.epochs, config.cosine_t_max, config.patience, config.cell_budget) == (epochs, epochs, patience, 2048)
    assert config.selection_metric == 'validation_visible_accuracy'
    assert config.scheduler == 'cosine' and config.device == 'auto'
    assert config.extraction_method == ('hybrid' if config.model_spec.is_adaptive else 'fractional')
    assert Path(config.run_dir) == cli.RUNS_DIR / f'{preset}_{model}_cosine'
    assert Path(config.dataset_root) == cli.DATASETS_DIR / preset


@pytest.mark.parametrize('model', list(cli.ARCHITECTURES))
def test_development_template_schedule_matches_cli(model):
    from cell_recognition.config import load_config

    template = load_config(cli.PROJECT_ROOT / 'configs' / f'{model}.toml')
    config = cli.training_config(parse('train', '--preset', 'development', '--model', model))
    for field in ('epochs', 'patience', 'scheduler', 'cosine_t_max', 'cosine_eta_min', 'selection_metric'):
        assert getattr(template, field) == getattr(config, field)


def test_development_schedule_overrides():
    config = cli.training_config(parse('train', '--preset', 'development', '--epochs', '75'))
    assert (config.epochs, config.cosine_t_max, config.patience) == (75, 75, 20)
    config = cli.training_config(parse('train', '--preset', 'development', '--epochs', '75',
                                       '--cosine-t-max', '90', '--patience', '12'))
    assert (config.epochs, config.cosine_t_max, config.patience) == (75, 90, 12)
    config = cli.training_config(parse('train', '--preset', 'development', '--no-early-stopping'))
    assert config.patience is None


@pytest.mark.parametrize('args', [('generate', '--workers', '0'), ('generate', '--png-compression', '10'),
    ('generate', '--train', '-1'), ('validate', '--dataset-name', '../escape'),
    ('train', '--run-name', 'a/b'), ('train', '--epochs', '0'), ('train', '--cell-budget', '0'),
    ('train', '--model', 'unknown'), ('evaluate', '--limit', '0'), ('evaluate', '--evaluation-name', '..')])
def test_invalid_arguments(args):
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("policy", ["safe", "extended"])
def test_generation_policy(tmp_path, monkeypatch, policy):
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    generate = Mock(return_value={'totals': {'exported_boards': 64}})
    monkeypatch.setitem(sys.modules, 'cell_recognition.dataset.generator', SimpleNamespace(generate_dataset=generate))
    cli.main(['generate', '--policy', policy])
    assert generate.call_args.args[1].policy == policy


def test_generation_forwards_preset_and_overrides(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    generate = Mock(return_value={'totals': {'exported_boards': 6}})
    monkeypatch.setitem(sys.modules, 'cell_recognition.dataset.generator', SimpleNamespace(generate_dataset=generate))
    cli.main(['generate', '--preset', 'development', '--dataset-name', 'custom', '--train', '3',
              '--val', '2', '--test', '1', '--workers', '2', '--no-progress',
              '--normal-weight', '.2', '--random-weight', '.5'])
    destination, config = generate.call_args.args
    assert destination == tmp_path / 'custom'
    assert (config.train, config.val, config.test, config.seed, config.workers, config.progress) == (3, 2, 1, 43, 2, False)
    assert config.gameplay_mode_weights == {"normal": .2, "random": .5}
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
    cli.main(['train', '--preset', 'development', '--run-name', 'cli-run', '--resume', '--epochs', '2'])
    state = read_checkpoint(last)
    assert state['epoch'] == 2 and state['config']['cosine_t_max'] == 2
    assert state['config']['extraction_method'] == 'fractional'
    assert state['config']['patience'] is None
    eval_args = ['evaluate', '--dataset-name', root.name, '--run-name', 'cli-run', '--device', 'cpu', '--limit', '1']
    cli.main(eval_args)
    destination = cli.EVALUATIONS_DIR / f'cli-run_best_on_{root.name}_limit1_seed42'
    assert (destination / 'complete.json').is_file()
    cli.main(eval_args)
    assert 'Reused evaluation:' in capsys.readouterr().out


def test_generation_default_mixture_matches_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path)
    generate = Mock(return_value={'totals': {'exported_boards': 0}})
    monkeypatch.setitem(sys.modules, 'cell_recognition.dataset.generator', SimpleNamespace(generate_dataset=generate))
    cli.main(['generate', '--workers', '1', '--no-progress'])
    config = generate.call_args.args[1]
    assert config.gameplay_mode_weights == {"normal": 50, "random": 50}


@pytest.mark.parametrize('preset', ['smoke', 'development'])
@pytest.mark.parametrize('model', list(cli.ARCHITECTURES))
def test_fresh_cli_matches_complete_model_template(model, preset, tmp_path, monkeypatch):
    from dataclasses import replace
    from cell_recognition.config import load_config
    monkeypatch.chdir(tmp_path)
    template = load_config(cli.PROJECT_ROOT / 'configs' / f'{model}.toml')
    expected = replace(template, dataset_root=cli.DATASETS_DIR / preset,
                       run_dir=cli.RUNS_DIR / f'{preset}_{model}_cosine',
                       epochs=cli.TRAINING_EPOCHS[preset], cosine_t_max=cli.TRAINING_EPOCHS[preset],
                       patience=cli.TRAINING_PATIENCE[preset])
    assert cli.training_config(parse('train', '--preset', preset, '--model', model)) == expected


def test_fresh_proto_uses_complete_direct_prototype_policy():
    from cell_recognition.config import load_config
    config = cli.training_config(parse('train', '--model', 'adaptive_surface_proto'))
    prototype = config.prototype
    assert prototype == load_config(cli.PROJECT_ROOT / 'configs' / 'adaptive_surface_proto.toml').prototype
    assert prototype['supervision_strategy'] == 'direct_prototypes'
    assert prototype['reference_policy'] == 'all'
    assert prototype['max_pairs_per_board'] == 0
    assert prototype['weights'] == {'content': 1., 'pass1_surface': 1., 'pass2_surface': 1.,
                                    'local_surface': .25, 'relation': .5, 'metric': 0.}
    assert prototype['curriculum'] == {'phase1_fraction': .2, 'phase2_fraction': .3,
        'reference_dropout': .05, 'group_dropout': .02, 'singleton_probability': .05,
        'incorrect_digit_probability': .02, 'blank_contamination_probability': .02}


def test_fresh_cli_explicit_overrides_last():
    args = parse('train', '--model', 'adaptive_surface_proto', '--dataset-name', 'custom-data',
                 '--run-name', 'custom-run', '--epochs', '7', '--cosine-t-max', '9',
                 '--cell-budget', '90', '--learning-rate', '.002', '--seed', '15',
                 '--workers', '2', '--device', 'cpu', '--no-early-stopping')
    config = cli.training_config(args)
    assert (config.epochs, config.cosine_t_max, config.patience) == (7, 9, None)
    assert (config.cell_budget, config.learning_rate, config.seed, config.workers, config.device) == (90, .002, 15, 2, 'cpu')
    assert Path(config.dataset_root) == cli.DATASETS_DIR / 'custom-data'
    assert Path(config.run_dir) == cli.RUNS_DIR / 'custom-run'
    assert config.prototype['supervision_strategy'] == 'direct_prototypes'
    assert cli.training_config(parse('train', '--model', 'adaptive_surface_proto', '--epochs', '7')).cosine_t_max == 7


def test_resume_historical_sampled_pair_config_ignores_current_template(tmp_path, monkeypatch):
    from cell_recognition import checkpoints, config as config_module
    from cell_recognition.models.architecture import ADAPTIVE_SURFACE_PROTO_ARCHITECTURE
    monkeypatch.setattr(cli, 'RUNS_DIR', tmp_path / 'runs')
    historical = config_module.TrainingConfig(tmp_path / 'historical-dataset', cli.RUNS_DIR / 'old',
                                               architecture=ADAPTIVE_SURFACE_PROTO_ARCHITECTURE, epochs=3)
    assert historical.prototype['supervision_strategy'] == 'sampled_pairs'
    snapshot = historical.to_dict()
    snapshot['prototype'].pop('supervision_strategy')
    monkeypatch.setattr(checkpoints, 'read_checkpoint', lambda path: {'config': snapshot})
    monkeypatch.setattr(config_module, 'load_config', lambda path: pytest.fail('Resume must not load a template'))
    resumed = cli.training_config(parse('train', '--run-name', 'old', '--resume', '--epochs', '4'))
    assert resumed.prototype == historical.prototype
    assert resumed.prototype['supervision_strategy'] == 'sampled_pairs'
    assert resumed.epochs == 4 and resumed.cosine_t_max == historical.cosine_t_max
    with pytest.raises(ValueError, match='only --epochs'):
        cli.training_config(parse('train', '--run-name', 'old', '--resume', '--patience', '2'))


def test_context_aggregation_cli():
    assert cli.training_config(parse('train')).context_aggregation == 'mean_std'
    assert cli.training_config(parse('train', '--context-aggregation', 'min_max')).context_aggregation == 'min_max'
    with pytest.raises(SystemExit):
        parse('train', '--context-aggregation', 'unknown')
