"""Mixed visual and gameplay boards through persisted training and evaluation."""
from dataclasses import replace
import json
from pathlib import Path

from cell_recognition.checkpoints import read_checkpoint
from cell_recognition.config import TrainingConfig
from cell_recognition.dataset import BoardDataset
from cell_recognition.dataset.generator import generate_dataset
from cell_recognition.evaluation_diagnostics import evaluated_metadata
from cell_recognition.evaluation_reporting import grouped_metrics
from cell_recognition.evaluation_runs import evaluate_run
from cell_recognition.experiment import run_experiment
from test_random_visual_generation import config_for


def _string_keys(value):
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        for item in value.values():
            _string_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _string_keys(item)


def _check_strata(report, total):
    assert report['num_boards'] == total
    modes = report['strata']['generation_mode']
    assert set(modes) == {'normal', 'random'}
    assert sum(group['boards'] for group in modes.values()) == total
    assert sum(group['boards'] for group in report['strata']['status'].values()) == modes['normal']['boards']
    _string_keys(report)
    json.dumps(report, sort_keys=True, allow_nan=False)


def test_mixed_training_checkpoint_resume_and_saved_evaluation(tmp_path, monkeypatch):
    from cell_recognition.dataset import generator
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {
        'source': {'commit': None}, 'environment': {'dependencies': {}}})
    root = tmp_path / 'dataset'
    generation = replace(config_for(), train=2, val=3, normal_probability=.5, random_probability=.5)
    generate_dataset(root, generation)
    for split in ('train', 'val'):
        boards = BoardDataset(root, split)
        assert {boards[i].metadata.provenance['generation_mode'] for i in range(len(boards))} == {'normal', 'random'}
        for i in range(len(boards)):
            annotation = boards[i].metadata.annotation
            if annotation['provenance']['generation_mode'] == 'random':
                assert annotation['source']['status'] is None
                assert all(annotation['provenance'][k] is None for k in
                           ('mine_count', 'mine_density', 'requested_progress', 'realized_progress', 'elapsed_seconds'))

    config = TrainingConfig(root, tmp_path / 'run', epochs=1, device='cpu', cell_budget=256)
    first = run_experiment(config, progress=None)
    _check_strata(first.history[0]['validation'], 3)
    run = Path(config.run_dir)
    assert read_checkpoint(run / 'last.pt')['epoch'] == read_checkpoint(run / 'best.pt')['epoch'] == 1
    assert json.loads((run / 'history.json').read_text()) == list(first.history)

    resumed = run_experiment(replace(config, epochs=2), resume=True, progress=None)
    assert resumed.resumed_from_epoch == 1
    assert read_checkpoint(run / 'last.pt')['epoch'] == 2
    for epoch in json.loads((run / 'history.json').read_text()):
        _check_strata(epoch['validation'], 3)

    evaluation = evaluate_run(run, root, tmp_path / 'evaluations', 'mixed', model='independent', device='cpu')
    _check_strata(evaluation.reports['val'], 3)
    _, metadata = evaluated_metadata(evaluation, 'val')
    _string_keys(grouped_metrics(evaluation.reports['val'], metadata))
    saved = json.loads((tmp_path / 'evaluations' / 'mixed' / 'val' / 'report.json').read_text())
    assert saved == evaluation.reports['val']
    again = evaluate_run(run, root, tmp_path / 'evaluations', 'mixed', model='independent', device='cpu')
    assert again.reused and again.reports == evaluation.reports
