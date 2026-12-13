"""Bounded headless execution of notebook configuration and saved-artifact views."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cell_recognition.notebook_reporting import prototype_history_rows
from cell_recognition.prototype_evaluation import summarize_prototype
from test_proto_registration import checkpoint
from test_prototype_evaluation import data as diagnostic_data


ROOT = Path(__file__).resolve().parents[1]


def notebook(name):
    return json.loads((ROOT / 'notebooks' / name).read_text())


def run_cell(cell, scope):
    exec(compile(''.join(cell['source']), '<notebook cell>', 'exec'), scope)


def test_notebook_structure_and_cleared_outputs():
    train = notebook('02_train.ipynb')
    evaluation = notebook('03_evaluate.ipynb')
    sections = [''.join(c['source']).splitlines()[0] for c in train['cells']
                if c['cell_type'] == 'markdown' and ''.join(c['source']).startswith('## ')]
    assert len(sections) == 6
    assert [line[:4] for line in sections] == [f'## {n}' for n in range(1, 7)]
    for doc in (train, evaluation):
        assert (doc['nbformat'], doc['nbformat_minor']) == (4, 5)
        ids = [cell.get('id') for cell in doc['cells']]
        assert all(ids) and len(set(ids)) == len(ids)
        for index, cell in enumerate(doc['cells']):
            if cell['cell_type'] == 'code':
                assert cell['outputs'] == [] and cell['execution_count'] is None
                compile(''.join(cell['source']), f'cell-{index}', 'exec')


@pytest.mark.parametrize('model', ['adaptive_surface_proto', 'independent'])
def test_training_notebook_saved_run_inspection_without_training(tmp_path, monkeypatch, model):
    monkeypatch.chdir(ROOT)
    cells = notebook('02_train.ipynb')['cells']
    scope = {}
    run_cell(cells[2], scope)
    displayed = []
    scope['display'] = displayed.append
    configured = ''.join(cells[4]['source']).replace('MODEL = "adaptive_surface_film"', f'MODEL = "{model}"')
    exec(compile(configured, '<configuration>', 'exec'), scope)
    config = replace(scope['config'], run_dir=str(tmp_path / model))
    scope['config'] = config
    if model == 'adaptive_surface_proto':
        assert config.model_spec.is_adaptive and config.prototype['weights']['relation'] == .5
    path = Path(config.run_dir)
    path.mkdir()
    state = checkpoint(config)
    metrics = {'mean_loss': 1.0, 'visible_nll': 1.0,
               'classification': {'accuracy': .5, 'macro_f1': .4},
               'board_metrics': {'mean_board_accuracy': .5, 'exact_board_accuracy': .2},
               'supervised_cells': 5}
    if model == 'adaptive_surface_proto':
        metrics['dual'] = {'combined_objective': 1.2}
        metrics['classification_mean_loss'] = 1.2
        metrics['prototype'] = {'phase': 2, 'optimization_objective': {'mean': 2.3},
                                'losses': {'content': {'mean': 1.1}}, 'assisted_boards': 1}
    history = [{'epoch': 1, 'learning_rate': .001, 'train': metrics, 'validation': metrics}]
    identity = {'dataset_name': 'fixture', 'schema_version': 5, 'config_sha256': 'a',
                'manifest_sha256': 'b', 'inventory_sha256': 'c'}
    state.update(history=history, dataset=identity)
    state['kind'] = 'last'
    torch.save(state, path / 'last.pt')
    torch.save(state | {'kind': 'best'}, path / 'best.pt')
    (path / 'history.json').write_text(json.dumps(history))
    (path / 'resolved_config.json').write_text(json.dumps(config.to_dict()))
    scope['run_experiment'] = lambda *a, **k: pytest.fail('Inspection must not train')
    run_cell(cells[14], scope)
    run_cell(cells[16], scope)
    run_cell(cells[-1], scope)
    if model == 'adaptive_surface_proto':
        rows = prototype_history_rows(history)
        assert rows[0]['weighted_objective'] == 2.3
        assert rows[0]['pass2_surface'] is None
        assert rows[0]['blank_usable_boards'] is None
        objective_plot = next(item.data for item in displayed if 'aria-label="Weighted ProtoNet training objective"' in item.data)
        classification_plot = next(item.data for item in displayed if 'aria-label="Classification loss (train and validation)"' in item.data)
        assert '>train</text>' in objective_plot and '>validation</text>' not in objective_plot
        assert '>train</text>' in classification_plot and '>validation</text>' in classification_plot
        assert 'validation classification loss' not in objective_plot
        del scope['history'][0]['train']['prototype']['optimization_objective']
        displayed.clear()
        run_cell(cells[16], scope)
        assert not any('aria-label="Weighted ProtoNet training objective"' in item.data for item in displayed)
    else:
        assert prototype_history_rows(history) == []
    assert displayed


def test_evaluation_notebook_saved_proto_and_historical_report(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(ROOT)
    cells = notebook('03_evaluate.ipynb')['cells']
    scope = {}
    run_cell(cells[2], scope)
    tables = []
    scope['show_table'] = lambda headers, rows: tables.append((headers, rows))
    predictions, arrays = diagnostic_data()
    report = summarize_prototype(predictions, arrays, .25)
    scope['result'] = SimpleNamespace(available_splits=('val',), reports={'val': {'prototype_diagnostics': report}})
    scope['evaluate_run'] = lambda *a, **k: pytest.fail('Saved inspection must not infer')
    run_cell(cells[-1], scope)
    assert any('Final visible' in headers for headers, _ in tables)
    assert any('Recall' in headers for headers, _ in tables)
    assert any('True / predicted' in headers for headers, _ in tables)
    scope['result'] = SimpleNamespace(available_splits=('val',), reports={'val': {}})
    run_cell(cells[-1], scope)
    assert 'unavailable' in capsys.readouterr().out.lower()
