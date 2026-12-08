"""Phase dataset generation and loading checks; run manually."""
from dataclasses import asdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import pytest

from grid_geometry.dataset.loader import PhaseDataset, inspect_dataset
from grid_geometry.dataset.config_identity import GENERATOR_REVISION, config_fingerprint
from grid_geometry.dataset.generator import GenerationConfig, generate_dataset
from grid_geometry.dataset.targets import PhaseGeometry


def _write_dataset(root):
    config = {'status': 'complete', 'generator': 'phase-grid-v1', 'generator_revision': GENERATOR_REVISION, 'input_size': [32, 32], 'boundary_width_ratio': .25, 'boundary_min_width': 2., 'representation_id': 'directional-phase-occupancy-boundary-v1',
              'train': 2, 'val': 0, 'test': 0}
    config["config_sha256"] = config_fingerprint(config)
    root.mkdir()
    (root / 'config.json').write_text(json.dumps(config))
    for split in ('train', 'val', 'test'):
        (root / split).mkdir()
    positive = {'known_box': [0, 0, 32, 32], 'known_pixel_fraction': 1., 'sample_id': '000000', 'split': 'train', 'board_id': 'board-a',
                'source': {'captured_size': [32, 32]}, 'preprocessing': {'requested_crop': [0, 0, 32, 32], 'selected_tile_box': [0, 0, 32, 32], 'actual_scale': [1, 1]},
                'geometry': asdict(PhaseGeometry(-20.5, -20.5, 8.25, 8.25, (-20.5, -20.5, 70., 70.)))}
    negative = {'known_box': [0, 0, 32, 32], 'known_pixel_fraction': 1., 'sample_id': '000001', 'split': 'train', 'board_id': None,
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
    assert image.shape == (3, 32, 32) and target.shape == (9, 32, 32)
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



@pytest.mark.parametrize("field,value", [
    ("known_box", [0, 0, 33, 32]),
    ("known_box", [0, 0, 0, 32]),
    ("known_box", [0, 0, 2.5, 32]),
    ("known_pixel_fraction", 0.5),
    ("known_mask", None),
])
def test_invalid_known_metadata_is_rejected(tmp_path, field, value):
    root = tmp_path / "dataset"
    _write_dataset(root)
    path = root / "train" / "000000.json"
    metadata = json.loads(path.read_text())
    metadata[field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="known_"):
        PhaseDataset(root, "train").load_sample(0)


def test_padded_samples_use_known_region_for_supervision(tmp_path):
    root = tmp_path / "dataset"
    _write_dataset(root)
    for name in ("000000", "000001"):
        path = root / "train" / f"{name}.json"
        metadata = json.loads(path.read_text())
        metadata["known_box"] = [3, 4, 20, 22]
        metadata["known_pixel_fraction"] = 17 * 18 / 1024
        path.write_text(json.dumps(metadata))
        sample = PhaseDataset(root, "train").load_sample(int(name))
        assert sample.occupancy_mask.sum() == 17 * 18
        assert not sample.occupancy_mask[:4].any()
        assert not (sample.phase_mask & ~sample.occupancy_mask).any()
        assert not sample.targets[5:, ~sample.occupancy_mask].any()
        if metadata["geometry"] is None:
            assert not sample.targets.any() and not sample.phase_mask.any()


def test_split_overlap_is_reported(tmp_path):
    root = tmp_path / 'dataset'; _write_dataset(root)
    config_path = root / 'config.json'; config = json.loads(config_path.read_text()); config['val'] = 1
    config['config_sha256'] = config_fingerprint(config)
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
    fractions = sample_fractions(size, geometry)
    assert fractions['phase_supervision_fraction'] == pytest.approx(phase.mean())
    assert fractions['grid_coverage_fraction'] == pytest.approx(phase.mean())
    assert fractions['grid_occupancy_fraction'] == pytest.approx((targets[4] * occupancy_mask).mean(), abs=1e-6)
    negative = sample_fractions(size, None)
    assert negative['phase_supervision_fraction'] is None and negative['grid_occupancy_fraction'] == 0


def test_dataset_identity_rejects_historical_and_changed_configuration(tmp_path):
    root = tmp_path / "dataset"
    _write_dataset(root)
    path = root / "config.json"
    config = json.loads(path.read_text())
    for key, value in (("generator_revision", 7), ("representation_id", "directional-phase-occupancy-v1")):
        altered = {**config, key: value}
        altered["config_sha256"] = config_fingerprint(altered)
        path.write_text(json.dumps(altered))
        with pytest.raises(ValueError):
            PhaseDataset(root, "train")
    altered = {**config, "boundary_width_ratio": .5}
    path.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="fingerprint"):
        PhaseDataset(root, "train")
