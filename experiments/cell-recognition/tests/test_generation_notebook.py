"""Headless contracts for the generation notebook's configuration and statistics."""
import json
from copy import deepcopy
import os
from pathlib import Path
from dataclasses import replace
from html import escape
from random import Random

import pytest

from cell_recognition.dataset import BoardDataset, validate_dataset
from cell_recognition.dataset.generation_config import GenerationConfig, default_sampling_policy
from cell_recognition.dataset.schema import config_fingerprint, source_input_size, source_pitch
from cell_recognition.dataset.statistics import PITCH_BIN_LABELS
from cell_recognition.dataset.constants import SPLITS
from cell_recognition.labels import VISIBLE_CLASSES, SURFACE_CLASSES, CONTENT_CLASSES
from test_random_visual_generation import config_for


NOTEBOOK = Path(__file__).resolve().parents[1] / 'notebooks' / '01_generate_dataset.ipynb'


def cells():
    notebook = json.loads(NOTEBOOK.read_text())
    assert all(not cell.get('outputs') and cell.get('execution_count') is None
               for cell in notebook['cells'] if cell['cell_type'] == 'code')
    return notebook['cells']


def execute(cell, scope):
    exec(compile(''.join(cell['source']), '<generation notebook>', 'exec'), scope)


@pytest.mark.parametrize("policy", ["safe", "extended"])
def test_notebook_configuration_and_saved_historical_probabilities(tmp_path, policy):
    tables = []
    scope = {'os': os, 'DATASETS': tmp_path, 'GenerationConfig': GenerationConfig,
             'config_fingerprint': config_fingerprint,
             'json': json, 'percent': lambda x: f'{x:.1%}',
             'show_table': lambda headers, rows, **kwargs: tables.append((kwargs.get('title'), rows))}
    cell = cells()[5]
    assert 'POLICY = "safe"\n' in cell["source"]
    if policy == "extended":
        cell["source"] = [line.replace('POLICY = "safe"', 'POLICY = "extended"') for line in cell["source"]]
    execute(cell, scope)
    config = scope['config']
    assert config.policy == policy
    assert config.sampling == default_sampling_policy(policy)
    assert scope["SAMPLING"] is config.sampling
    assert scope["destination"] == tmp_path / f"smoke_{policy}"
    assert config.sampling.gameplay == GenerationConfig().sampling.gameplay
    assert dict(tables[-1][1]) == {'normal': '50.0%', 'random': '50.0%'}


def test_notebook_mixed_statistics_and_examples(tmp_path, monkeypatch):
    from cell_recognition.dataset import generator
    monkeypatch.setattr(generator, 'run_provenance', lambda *args: {
        'source': {'commit': None}, 'environment': {'dependencies': {}}})
    root = tmp_path / 'mixed'
    config = replace(config_for(weights={'normal': 1, 'random': 1}), train=12, val=0)
    generation = next(cell for cell in cells() if cell['id'] == 'cell-migration-07')
    execute(generation, {'destination': root, 'config': config})
    report = validate_dataset(root, level='metadata')
    assert report['valid']
    tables = []
    scope = {'require_valid': lambda: None, 'validation_report': report, 'SPLITS': SPLITS,
             'stored_config': config.to_dict(), 'PITCH_BIN_LABELS': PITCH_BIN_LABELS,
             'VISIBLE_CLASSES': VISIBLE_CLASSES, 'SURFACE_CLASSES': SURFACE_CLASSES, 'CONTENT_CLASSES': CONTENT_CLASSES,
             'show_table': lambda headers, rows, **kw: tables.append((headers, rows, kw)),
             'percent': lambda x: '—' if x is None else f'{x:.1%}',
             'label': lambda x: str(x).replace('_', ' ').capitalize(), 'escape': escape,
             'display': lambda *args: None, 'HTML': lambda x: x,
             'datasets': {split: BoardDataset(root, split) for split in SPLITS}, 'Random': Random,
             'source_input_size': source_input_size, 'source_pitch': source_pitch,
             'appearance': lambda metadata: metadata.provenance['sampling']['games'][0]['appearance']['appearance_mode'],
             'preview': lambda *args, **kw: '', 'caption': lambda metadata: str(metadata.annotation['source']['status'])}
    execute(cells()[15], scope)
    execute(cells()[17], scope)
    mode_table = next(rows for headers, rows, _ in tables if headers[0] == 'Generation mode')
    assert [row[0] for row in mode_table] == ['normal', 'random', 'balanced']
    overall = report['statistics']['board_distributions']
    assert sum(overall['gameplay_state'].values()) == overall['generation_mode']['normal']
    visible = next((headers, rows) for headers, rows, kw in tables
                   if kw.get('title') == 'Visible classes by generation mode · count / share of mode cells')
    assert visible[0] == ['Visible class', 'Overall', 'Normal', 'Random', 'Balanced']
    assert all(row[-1] == '0 / —' for row in visible[1])
    scope['STATISTICS_SPLIT'] = 'val'
    scope['stats'] = report['splits']['val']['statistics']
    execute(cells()[17], scope)
    assert tables[-1][0][1] == 'Val'
    execute(cells()[19], scope)
    assert {item[2].provenance['generation_mode'] for item in scope['selected']} == {'normal', 'random'}
    for item in scope['selected']:
        mode = item[2].provenance['generation_mode']
        statuses = {value for name, value in scope['traits'](item) if name == 'status'}
        assert statuses == ({item[2].annotation['source']['status']} if mode == 'normal' else set())

    normal = next(item for item in scope['selected'] if item[2].provenance['generation_mode'] == 'normal')
    balanced = deepcopy(normal)
    balanced[2].provenance['generation_mode'] = 'balanced'
    balanced[2].annotation['source']['status'] = 'lost'
    assert ('status', 'lost') in scope['traits'](balanced)
