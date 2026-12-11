"""Named evaluation artifacts independent of the original training dataset."""

from hashlib import sha256
import json
from pathlib import Path

from .checkpoints import load_model_from_checkpoint, write_json
from .dataset.loader import NumericDataset
from .evaluation import IndexedCrops, evaluate_split, select_indices
from .training import select_device

EVALUATION_VERSION = 1
EVALUATION_SPLITS = ('val', 'test')


def _hash(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _name(value):
    if not isinstance(value, str) or not value or value in ('.', '..') or '/' in value or '\\' in value:
        raise ValueError('Invalid evaluation name')
    return value


def evaluate_run(run_dir, dataset_root, evaluations_dir, name, *, checkpoint='best',
                 device='auto', limit=None, seed=42, batch_size=None, workers=None, progress=True):
    """Save a new evaluation; never overwrite completed or incomplete results.

    Evaluation only reads validation/test data and does not require the original
    training dataset. A caller may explicitly evaluate a different dataset.
    """
    if checkpoint not in ('best', 'last'):
        raise ValueError('Unknown checkpoint selection')
    select_indices(0, limit, seed)
    run_dir, dataset_root = Path(run_dir).resolve(), Path(dataset_root).resolve()
    destination = Path(evaluations_dir).resolve() / _name(name)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f'Evaluation already exists: {destination}')
    if any(destination == root or root in destination.parents or destination in root.parents
           for root in (run_dir, dataset_root)):
        raise ValueError('Evaluation destination must be separate from run and dataset')
    path = run_dir / f'{checkpoint}.pt'
    resolved = select_device(device)
    checkpoint_hash = _hash(path)
    loaded = load_model_from_checkpoint(path, device=str(resolved))
    if loaded.metadata['kind'] != checkpoint or _hash(path) != checkpoint_hash:
        raise ValueError('Checkpoint kind or content changed')
    config = loaded.metadata['config']
    batch_size = config['batch_size'] if batch_size is None else batch_size
    workers = config['workers'] if workers is None else workers
    if type(batch_size) is not int or batch_size < 1 or type(workers) is not int or workers < 0:
        raise ValueError('Invalid evaluation batch size or worker count')
    sources = {split: NumericDataset(dataset_root, split) for split in EVALUATION_SPLITS}
    datasets = {split: IndexedCrops(source, select_indices(len(source), limit, seed))
                for split, source in sources.items()}
    if not any(map(len, datasets.values())):
        raise ValueError('Evaluation requires a nonempty validation or test split')
    # Hash the manifests and selected PNGs, not the unrelated train split.
    files = [dataset_root / 'dataset.json']
    for split, dataset in datasets.items():
        files.append(dataset.directory / 'annotations.jsonl')
        files.extend(dataset.directory / row['image'] for row in dataset.records)
    identity = {str(path.relative_to(dataset_root)): _hash(path) for path in files}
    destination.mkdir(parents=True, exist_ok=False)
    marker = destination / '_INCOMPLETE'
    marker.touch()
    report = {'evaluation_version': EVALUATION_VERSION, 'checkpoint': checkpoint,
              'checkpoint_epoch': loaded.metadata['epoch'], 'checkpoint_sha256': checkpoint_hash,
              'architecture': loaded.metadata['architecture'], 'preprocessing': loaded.metadata['preprocessing'],
              'labels': loaded.metadata['labels'], 'run_dir': str(run_dir), 'dataset_root': str(dataset_root),
              'training_dataset': loaded.metadata['dataset'], 'decoder': 'greedy',
              'device': str(resolved), 'limit': limit, 'seed': seed, 'batch_size': batch_size,
              'workers': workers, 'dataset_files': identity, 'splits': {}}
    for split, dataset in datasets.items():
        predictions, metrics = evaluate_split(loaded.model, dataset, resolved, batch_size=batch_size,
                                               workers=workers, progress=progress)
        with (destination / f'{split}_predictions.jsonl').open('w', encoding='utf-8') as stream:
            for row in predictions:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
        report['splits'][split] = {**metrics, 'available_samples': len(sources[split])}
    if any(_hash(dataset_root / relative) != digest for relative, digest in identity.items()):
        raise ValueError('Evaluation dataset changed during execution')
    write_json(destination / 'report.json', report)
    marker.unlink()
    return report
