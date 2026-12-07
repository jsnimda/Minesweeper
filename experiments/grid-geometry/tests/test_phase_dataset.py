"""Phase dataset generation and loading checks; run manually."""
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest

from grid_geometry.dataset.loader import PhaseDataset, inspect_dataset
from grid_geometry.dataset.generator import GenerationConfig, generate_dataset
from grid_geometry.dataset.targets import PhaseGeometry


def _write_dataset(root):
    config = {'status': 'complete', 'generator': 'phase-grid-v1', 'generator_revision': 7, 'input_size': [32, 32], 'transition_ratio': .25, 'occupancy_target_mode': 'smooth',
              'train': 2, 'val': 0, 'test': 0}
    root.mkdir()
    (root / 'config.json').write_text(json.dumps(config))
    for split in ('train', 'val', 'test'):
        (root / split).mkdir()
    positive = {'sample_id': '000000', 'split': 'train', 'board_id': 'board-a',
                'geometry': asdict(PhaseGeometry(-20.5, -20.5, 8.25, 8.25, (-20.5, -20.5, 70., 70.)))}
    negative = {'sample_id': '000001', 'split': 'train', 'board_id': None,
                'geometry': None}
    for record in (positive, negative):
        name = record['sample_id']
        Image.new('RGB', (32, 32), 'white').save(root / 'train' / f'{name}.png')
        (root / 'train' / f'{name}.json').write_text(json.dumps(record))
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in (positive, negative)))


def test_loader_positive_negative_and_interior(tmp_path):
    root = tmp_path / 'dataset'; _write_dataset(root)
    dataset = PhaseDataset(root, 'train')
    image, target, phase, occupancy = dataset[0]
    assert image.shape == (3, 32, 32) and target.shape == (5, 32, 32)
    assert phase.all() and occupancy.all() and (target[4] == 1).all()
    _, negative, phase, occupancy = dataset[1]
    assert not phase.any() and not negative.any() and occupancy.all()
    assert inspect_dataset(root)['split_counts'] == {'train': 2, 'val': 0, 'test': 0}










def test_true_boundary_with_full_occupancy_supervision(tmp_path):
    root = tmp_path / 'dataset'; _write_dataset(root)
    path = root / 'train' / '000000.json'
    metadata = json.loads(path.read_text())
    metadata['geometry'] = asdict(PhaseGeometry(8.5, 8.5, 8., 8., (8.5, 8.5, 28.5, 28.5)))
    path.write_text(json.dumps(metadata))
    sample = PhaseDataset(root, 'train').load_sample(0)
    assert sample.targets[4, 15, 8].item() == pytest.approx(.5)
    assert sample.targets[4, 15, 0].item() == 0
    assert sample.occupancy_mask.all()



@pytest.mark.parametrize('field', ['known_box', 'known_mask', 'known_pixel_fraction'])
def test_obsolete_padding_metadata_is_rejected(tmp_path, field):
    root = tmp_path / 'dataset'; _write_dataset(root)
    path = root / 'train' / '000000.json'
    metadata = json.loads(path.read_text())
    metadata[field] = [0, 0, 32, 32] if field == 'known_box' else None
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match='padding supervision metadata'):
        PhaseDataset(root, 'train').load_sample(0)

def test_split_overlap_is_reported(tmp_path):
    root = tmp_path / 'dataset'; _write_dataset(root)
    config_path = root / 'config.json'; config = json.loads(config_path.read_text()); config['val'] = 1
    config_path.write_text(json.dumps(config))
    record = json.loads((root / 'train' / '000000.json').read_text())
    record['split'] = 'val'
    (root / 'val' / '000000.json').write_text(json.dumps(record))
    Image.new('RGB', (32, 32)).save(root / 'val' / '000000.png')
    with (root / 'manifest.jsonl').open('a') as handle:
        handle.write(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='identity overlap'):
        inspect_dataset(root)




def test_compact_fractions_match_targets_with_fractional_geometry():
    from grid_geometry.dataset.generator import sample_fractions
    from grid_geometry.dataset.targets import phase_targets

    size = (32, 24)
    geometry = PhaseGeometry(2.25, -2.5, 7.5, 9.25, (2.5, -1.25, 24.5, 19.75))
    targets, phase, occupancy_mask = phase_targets(size, geometry)
    fractions = sample_fractions(size, geometry, .25)
    assert fractions['phase_supervision_fraction'] == pytest.approx(phase.mean())
    assert fractions['grid_coverage_fraction'] == pytest.approx(phase.mean())
    assert fractions['grid_occupancy_fraction'] == pytest.approx((targets[4] * occupancy_mask).mean(), abs=1e-6)
    negative = sample_fractions(size, None, .25)
    assert negative['phase_supervision_fraction'] is None and negative['grid_occupancy_fraction'] == 0
