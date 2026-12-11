"""Read-only verification of exported numeric datasets."""

from pathlib import Path

from tqdm.auto import tqdm
from synthetic_scenes.generation import sample_attempt_seed

from .crops import input_size, validate_display
from .generation_config import GenerationConfig, SPLITS, sample_assignments
from .loader import NumericDataset


def validate_dataset(root, *, verify_images=True, progress=True):
    """Validate saved settings, assignments, seed isolation, crops and optionally PNGs."""
    root = Path(root)
    datasets = {split: NumericDataset(root, split) for split in SPLITS}
    descriptor = datasets['train'].descriptor
    config = GenerationConfig.from_dict(descriptor['configuration'])
    source_seeds = set()
    sizes = {}
    for split, dataset in datasets.items():
        if dataset.descriptor != descriptor or len(dataset) != getattr(config, split):
            raise ValueError(f'Saved configuration or count differs: {split}')
        assignments = sample_assignments(config.seed, split, len(dataset))
        expected = {record['image'] for record in dataset.records}
        actual = {path.relative_to(dataset.directory).as_posix()
                  for path in (dataset.directory / 'images').iterdir() if path.is_file()}
        if expected != actual:
            raise ValueError(f'Image directory and manifest disagree: {split}')
        sizes[split] = 0
        for index, record in enumerate(tqdm(dataset.records, desc=f'Verify {split}', unit='crop', disable=not progress)):
            if (record['style'], record['component']) != assignments[index]:
                raise ValueError(f'Unexpected assignment: {split}/{record["id"]}')
            if record['source'].get('render_mode', 'full_region') != config.render_mode:
                raise ValueError(f'Unexpected render mode: {split}/{record["id"]}')
            if record['attempts'] > config.max_attempts:
                raise ValueError(f'Attempt limit exceeded: {split}/{record["id"]}')
            seed = record['source']['attempt_seed']
            expected_seed = sample_attempt_seed(config.seed, split, index, record['attempts'] - 1, 'source')
            if seed != expected_seed or seed in source_seeds:
                raise ValueError(f'Unexpected or repeated source seed: {split}/{record["id"]}')
            source_seeds.add(seed)
            validate_display(record, (0, 0, *record['size']), min_ink_height=config.min_ink_height,
                             min_ink_width=config.min_ink_width,
                             legacy_thresholds='numeric_legibility' not in record['source'])
            diagnostic = record['source'].get('numeric_legibility')
            if diagnostic is not None and not diagnostic['after']['minimum_met']:
                raise ValueError(f'Unmet saved numeric legibility target: {split}/{record["id"]}')
            sizes[split] += (dataset.directory / record['image']).stat().st_size
            if verify_images:
                image, _ = dataset[index]
                if image.size != input_size(record['size']):
                    raise ValueError(f'Unexpected model input size: {split}/{record["id"]}')
    return datasets, sizes
