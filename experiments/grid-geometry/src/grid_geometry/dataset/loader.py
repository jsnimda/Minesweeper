"""Load compact phase dataset samples and generate dense targets on demand."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from .config_identity import SUPPORTED_REVISIONS, config_fingerprint
from .targets import (PhaseGeometry, critical_occupancy_mask, known_mask_from_metadata,
                      phase_targets, validate_boundary_parameters)
from ..representation import CHANNEL_COUNT, REPRESENTATION_ID


@dataclass(frozen=True)
class PhaseSample:
    image: torch.Tensor
    targets: torch.Tensor
    phase_mask: torch.Tensor
    occupancy_mask: torch.Tensor
    metadata: dict

    @property
    def critical_mask(self):
        """Reconstruct the critical occupancy region without changing stored data."""
        data = self.metadata.get('geometry')
        geometry = PhaseGeometry(**data) if data is not None else None
        height, width = self.occupancy_mask.shape
        return torch.from_numpy(critical_occupancy_mask(
            (width, height), geometry, self.occupancy_mask.numpy(), self.metadata['known_box']))


class PhaseDataset(Dataset):
    """Read a split written by dataset.generator; indexing is batchable."""

    def __init__(self, root, split, *, require_nonempty=False):
        if split not in ('train', 'val', 'test'):
            raise ValueError('split must be train, val or test')
        self.root = Path(root)
        self.split = split
        config = json.loads((self.root / 'config.json').read_text(encoding='utf-8'))
        if (self.root / '_INCOMPLETE').exists() or config.get('status') != 'complete':
            raise ValueError('dataset generation is incomplete')
        if config.get('generator') != 'phase-grid-v1':
            raise ValueError('missing or incompatible phase dataset format')
        revision = config.get('generator_revision')
        if type(revision) is not int or revision not in SUPPORTED_REVISIONS:
            raise ValueError('missing or unsupported generator revision')
        if config.get("config_sha256") != config_fingerprint(config):
            raise ValueError("invalid dataset config fingerprint")
        self.size = tuple(config['input_size'])
        if len(self.size) != 2 or any(type(v) is not int or v <= 0 for v in self.size):
            raise ValueError('invalid dataset input_size')
        if config.get("representation_id") != REPRESENTATION_ID:
            raise ValueError("incompatible dataset representation")
        self.boundary_width_ratio = config.get("boundary_width_ratio")
        self.boundary_min_width = config.get("boundary_min_width")
        validate_boundary_parameters(self.boundary_width_ratio, self.boundary_min_width)
        directory = self.root / split
        images = {p.stem for p in directory.glob('*.png')}
        annotations = {p.stem for p in directory.glob('*.json')}
        if images != annotations:
            raise ValueError(f'unpaired images and metadata in {directory}')
        self.names = sorted(images)
        if not directory.is_dir() or (require_nonempty and not self.names):
            raise ValueError(f'empty or missing required split: {directory}')

    def __len__(self):
        return len(self.names)

    def __getitem__(self, index):
        sample = self.load_sample(index)
        return sample.image, sample.targets, sample.phase_mask, sample.occupancy_mask

    def load_sample(self, index):
        name = self.names[index]
        directory = self.root / self.split
        metadata = json.loads((directory / f'{name}.json').read_text(encoding='utf-8'))
        if metadata['sample_id'] != name or metadata['split'] != self.split:
            raise ValueError(f'invalid identity in {name}.json')
        with Image.open(directory / f'{name}.png') as image:
            if image.size != self.size:
                raise ValueError(f'invalid image dimensions for {name}')
            rgb = np.asarray(image.convert('RGB'), dtype=np.float32).transpose(2, 0, 1).copy() / 255.
        known_mask = known_mask_from_metadata(self.size, metadata)
        data = metadata.get('geometry')
        if (data is None) != (metadata.get('board_id') is None):
            raise ValueError(f'inconsistent geometry and board identity in {name}.json')
        geometry = PhaseGeometry(**data) if data is not None else None
        targets, phase_mask, occupancy_mask = phase_targets(self.size, geometry,
            boundary_width_ratio=self.boundary_width_ratio, boundary_min_width=self.boundary_min_width,
            known_mask=known_mask, observed_box=metadata["known_box"])
        return PhaseSample(torch.from_numpy(rgb), torch.from_numpy(targets),
                           torch.from_numpy(phase_mask), torch.from_numpy(occupancy_mask), metadata)


def inspect_dataset(root, *, check_targets=True):
    """Stream file, metadata, tensor and cross-split identity integrity checks."""
    root = Path(root)
    config = json.loads((root / 'config.json').read_text(encoding='utf-8'))
    ids = {}
    counts = {}
    expected_manifest = set()
    for split in ('train', 'val', 'test'):
        dataset = PhaseDataset(root, split)
        counts[split] = len(dataset)
        if len(dataset) != config[split]:
            raise ValueError(f'incorrect {split} sample count')
        ids[split] = set()
        for index, name in enumerate(dataset.names):
            metadata = json.loads((root / split / f'{name}.json').read_text(encoding='utf-8'))
            if metadata['split'] != split or metadata['sample_id'] != name:
                raise ValueError(f'incorrect sample identity: {split}/{name}')
            expected_manifest.add((split, name))
            board_id = metadata.get('board_id')
            if board_id is not None:
                if metadata.get('geometry') is None:
                    raise ValueError(f'positive sample lacks geometry: {split}/{name}')
                ids[split].add(board_id)
            elif metadata.get('geometry') is not None:
                raise ValueError(f'negative sample contains geometry: {split}/{name}')
            if check_targets:
                sample = dataset.load_sample(index)
                width, height = dataset.size
                if sample.image.shape != (3, height, width) or sample.targets.shape != (CHANNEL_COUNT, height, width):
                    raise ValueError(f'invalid tensor shape: {split}/{name}')
                if not torch.isfinite(sample.targets).all() or sample.targets[:4].abs().max() > 1.00001 or sample.targets[4:].min() < 0 or sample.targets[4:].max() > 1:
                    raise ValueError(f'invalid target values: {split}/{name}')
                if sample.phase_mask.shape != (height, width) or sample.occupancy_mask.shape != (height, width):
                    raise ValueError(f'invalid mask shape: {split}/{name}')
                if (sample.phase_mask & ~sample.occupancy_mask).any() or (board_id is None and sample.phase_mask.any()):
                    raise ValueError(f'inconsistent supervision masks: {split}/{name}')
                if board_id is None and sample.targets.any():
                    raise ValueError(f'negative sample has positive targets: {split}/{name}')
                expected_known = torch.from_numpy(known_mask_from_metadata(dataset.size, metadata))
                if not torch.equal(sample.occupancy_mask, expected_known):
                    raise ValueError(f'invalid known supervision mask: {split}/{name}')
                if sample.targets[5:, ~sample.occupancy_mask].any():
                    raise ValueError(f'boundary targets outside known region: {split}/{name}')
    actual_manifest = []
    with (root / 'manifest.jsonl').open(encoding='utf-8') as handle:
        for line in handle:
            record = json.loads(line)
            actual_manifest.append((record['split'], record['sample_id']))
    if len(actual_manifest) != len(expected_manifest) or set(actual_manifest) != expected_manifest:
        raise ValueError('manifest and sample files differ')
    overlap = {f'{a}:{b}': len(ids[a] & ids[b]) for a, b in (('train', 'val'), ('train', 'test'), ('val', 'test'))}
    if any(overlap.values()):
        raise ValueError(f'cross-split board identity overlap: {overlap}')
    return {'split_counts': counts, 'unique_board_ids': {k: len(v) for k, v in ids.items()}, 'board_identity_overlap': overlap}
