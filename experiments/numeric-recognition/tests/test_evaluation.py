"""Held-out numeric evaluation, deterministic subsets and artifact protection."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest
import torch

from numeric_recognition import cli
from numeric_recognition.config import preset
from numeric_recognition.evaluation import prediction_record, select_indices, summarize_predictions
from numeric_recognition.evaluation_runs import evaluate_run
from numeric_recognition.experiment import fit
from test_training_data import write_dataset


def test_selection():
    assert select_indices(0) == ()
    assert select_indices(3, 10) == (0, 1, 2)
    a = select_indices(100, 12, 42)
    assert len(set(a)) == 12 and list(a) == sorted(a)
    assert a == select_indices(100, 12, 42)
    assert a != select_indices(100, 12, 43)
    for limit in (0, -1, True):
        with pytest.raises(ValueError):
            select_indices(10, limit)


def test_prediction_metrics():
    record = {'id': '000000', 'image': 'images/000000.png', 'split': 'val', 'style': 'classic',
              'component': 'mine_counter', 'text': '007', 'value': 7, 'size': [25, 12],
              'characters': [{'character': ch, 'ink_box': [0, 0, 3, 5]} for ch in '007'],
              'source': {'appearance': {'numeric_appearance': None}, 'crop_mode': 'exact'}}
    a = prediction_record(record, '7', 0.5, 24)
    b = prediction_record({**record, 'id': '000001'}, '', 1., 25)
    c = prediction_record({**record, 'id': '000002'}, '007', 0.25, 20)
    assert a['value_correct'] and not a['exact'] and a['edits'] == 2
    assert b['predicted_value'] is None and b['edits'] == 3
    report = summarize_predictions([a, b, c])
    metrics = report['metrics']
    assert metrics['sequence_accuracy'] == 1/3
    assert metrics['numeric_value_accuracy'] == 2/3
    assert metrics['cer'] == 5/9
    assert metrics['mean_loss'] == pytest.approx(1.75/3)
    assert metrics['blank_frame_fraction'] == 69/75
    assert report['groups']['repeated']['yes']['samples'] == 3
    assert report['groups']['appearance']['native']['samples'] == 3
    spatial = [prediction_record(record, '7', .5, 24, last_nonblank_column=24),
               prediction_record({**record, 'id': '000001'}, '', 1., 25, last_nonblank_column=None),
               prediction_record({**record, 'id': '000002'}, '007', .25, 20, last_nonblank_column=2)]
    diagnostic = summarize_predictions(spatial)['metrics']
    assert diagnostic['last_column_emission_rate'] == 1/3
    assert diagnostic['right_of_final_ink_rate'] == 1/3
    with pytest.raises(ValueError, match='complete evaluated subset'):
        summarize_predictions([a, spatial[1]])
    assert summarize_predictions([])['metrics'] is None


def snapshot(root):
    return {str(p.relative_to(root)): sha256(p.read_bytes()).hexdigest()
            for p in root.rglob('*') if p.is_file()}


@pytest.fixture
def run(tmp_path):
    data = tmp_path / 'data'
    write_dataset(data)
    directory = tmp_path / 'run'
    cfg = preset('smoke', data, directory, epochs=1, cosine_t_max=1, device='cpu', batch_size=2)
    fit(cfg, progress=False)
    return data, directory


def test_evaluation_roundtrip(run, tmp_path):
    data, directory = run
    before_data, before_run = snapshot(data), snapshot(directory)
    target = tmp_path / 'evaluations'
    result = evaluate_run(directory, data, target, 'smoke_best_on_smoke', device='cpu', progress=False)
    assert result['checkpoint_epoch'] == 1
    val = result['splits']['val']
    assert val['samples'] == 2 and val['metrics']['samples'] == 2
    assert val['metrics']['mean_loss'] == pytest.approx(json.loads((directory / 'history.json').read_text())[0]['validation']['mean_loss'], abs=1e-6)
    assert result['splits']['test']['metrics'] is None
    saved = target / 'smoke_best_on_smoke'
    assert not (saved / '_INCOMPLETE').exists()
    rows = [json.loads(line) for line in (saved / 'val_predictions.jsonl').read_text().splitlines()]
    assert [row['id'] for row in rows] == ['000000', '000001']
    assert all('last_nonblank_column' in row for row in rows)
    assert 'right_of_final_ink_rate' in val['metrics']
    assert json.loads((saved / 'report.json').read_text()) == result
    assert snapshot(data) == before_data and snapshot(directory) == before_run
    with pytest.raises(FileExistsError):
        evaluate_run(directory, data, target, saved.name, device='cpu', progress=False)


def test_independent_test_only(run, tmp_path):
    data, directory = run
    separate = tmp_path / 'independent'
    shutil.copytree(data, separate)
    # Only test images remain; neither the training dataset nor train split is needed.
    shutil.rmtree(separate / 'test')
    (separate / 'val').rename(separate / 'test')
    (separate / 'val' / 'images').mkdir(parents=True)
    (separate / 'val' / 'annotations.jsonl').touch()
    manifest = separate / 'test' / 'annotations.jsonl'
    rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    manifest.write_text(''.join(json.dumps({**row, 'split': 'test'}) + '\n' for row in rows))
    shutil.rmtree(separate / 'train')
    (separate / 'dataset.json').write_text(json.dumps({'schema_version': 1, 'counts': {'train': 0, 'val': 0, 'test': 2}}))
    shutil.rmtree(data)
    result = evaluate_run(directory, separate, tmp_path / 'evaluations', 'independent', checkpoint='last',
                          device='cpu', limit=1, progress=False)
    assert result['splits']['val']['metrics'] is None
    assert result['splits']['test']['samples'] == 1
    assert result['splits']['test']['available_samples'] == 2
    assert all(not name.startswith('train/') for name in result['dataset_files'])


def test_cli_dispatch(tmp_path, monkeypatch):
    from numeric_recognition import evaluation_runs
    calls = []
    monkeypatch.setattr(cli, 'RUNS_DIR', tmp_path / 'runs')
    monkeypatch.setattr(cli, 'DATASETS_DIR', tmp_path / 'datasets')
    monkeypatch.setattr(cli, 'EVALUATIONS_DIR', tmp_path / 'evaluations')
    def evaluate(*args, **kwargs):
        calls.append((args, kwargs))
        return {'splits': {}}
    monkeypatch.setattr(evaluation_runs, 'evaluate_run', evaluate)
    assert cli.main(['evaluate', '--preset', 'development', '--dataset-name', 'evaluation_only',
                     '--limit', '20', '--no-progress']) == 0
    args, kwargs = calls[0]
    assert args == (tmp_path / 'runs' / 'development', tmp_path / 'datasets' / 'evaluation_only',
                    tmp_path / 'evaluations', 'development_best_on_evaluation_only_limit20_seed42')
    assert kwargs['limit'] == 20 and kwargs['progress'] is False
