"""Training configuration, metadata-only planning and real PNG collation."""

from collections import Counter
import json
import math

import pytest
from PIL import Image
import torch

from numeric_recognition.config import TrainingConfig, load_config, preset
from numeric_recognition.data import NumericBatchSampler, collate_numeric, make_numeric_loader
from numeric_recognition.dataset.crops import input_size
from numeric_recognition.dataset.loader import NumericDataset
from numeric_recognition.decoding import decode_greedy
from numeric_recognition.loss import ctc_loss
from numeric_recognition.models import NumericCTCNet


@pytest.mark.parametrize('name,epochs,batch,patience', [('smoke', 2, 32, None), ('development', 100, 128, 20)])
def test_training_presets(tmp_path, name, epochs, batch, patience):
    config = preset(name, tmp_path / 'data', tmp_path / 'runs')
    assert (config.epochs, config.batch_size, config.patience) == (epochs, batch, patience)
    assert config.warmup_fraction == .01 and config.warmup_start_factor == .1
    assert config.scheduler == 'cosine' and config.min_learning_rate == 1e-5
    assert TrainingConfig.from_dict(json.loads(json.dumps(config.to_dict()))) == config


@pytest.mark.parametrize('settings', [
    {'epochs': 0}, {'batch_size': True}, {'workers': -1}, {'seed': 2**32}, {'patience': 0},
    {'learning_rate': 0}, {'learning_rate': float('nan')}, {'weight_decay': -1},
    {'min_learning_rate': .01}, {'warmup_fraction': 1}, {'warmup_fraction': -.1},
    {'warmup_start_factor': 0}, {'warmup_start_factor': 1.1}, {'gradient_clip_norm': 0},
    {'scheduler': 'none'}, {'scheduler': 'plateau'}, {'precision': 'amp'},
    {'train_split': 'test'}, {'validation_split': 'test'}, {'device': 'gpu'},
    {'train_shuffle': 1}, {'selection_metric': 'loss'}, {'architecture': 'unknown'},
])
def test_invalid_training_config(tmp_path, settings):
    with pytest.raises(ValueError):
        TrainingConfig(tmp_path / 'data', tmp_path / 'run', **settings)


def test_config_paths_and_scheduler_override(tmp_path):
    path = tmp_path / 'config.toml'
    path.write_text('dataset_root = "data"\nrun_dir = "run"\nscheduler = "none"\nwarmup_fraction = 0\n')
    config = load_config(path)
    assert config.dataset_root == str(tmp_path / 'data')
    assert config.run_dir == str(tmp_path / 'run')
    assert config.scheduler == 'none'
    with pytest.raises(ValueError):
        TrainingConfig(tmp_path / 'data', tmp_path / 'data' / 'run')
    with pytest.raises(ValueError):
        TrainingConfig.from_dict(config.to_dict() | {'typo': 1})
    with pytest.raises(ValueError):
        TrainingConfig.from_dict({})


class MetadataOnly:
    def __init__(self, sizes):
        self.records = [{'size': size} for size in sizes]

    def __getitem__(self, index):
        raise AssertionError('Planning must not load images')


@pytest.mark.parametrize('batch_size', [1, 3, 8, 128])
@pytest.mark.parametrize('shuffle', [False, True])
def test_sampler_coverage_length_and_height(batch_size, shuffle):
    data = MetadataOnly([(20 + i % 17, h) for h in (6, 7, 8, 9, 12, 48, 72) for i in range(23)])
    sampler = NumericBatchSampler(data, batch_size, shuffle=shuffle)
    heights = Counter(h for _, h in sampler.sizes)
    expected = sum(math.ceil(n / batch_size) for n in heights.values())
    for epoch in range(3):
        sampler.set_epoch(epoch)
        batches = list(sampler)
        assert len(batches) == len(sampler) == expected
        assert sorted(i for batch in batches for i in batch) == list(range(len(data.records)))
        assert all(0 < len(batch) <= batch_size for batch in batches)
        assert all(len({sampler.sizes[i][1] for i in batch}) == 1 for batch in batches)
        assert 0 <= sampler.padding_fraction() < 1


def test_sampler_randomness_and_width_locality():
    data = MetadataOnly([(w, 12) for w in range(10, 210)])
    sampler = NumericBatchSampler(data, 8, shuffle=True, seed=123)
    first = list(sampler)
    assert first == list(sampler) == list(NumericBatchSampler(data, 8, shuffle=True, seed=123))
    sampler.set_epoch(1)
    assert first != list(sampler)
    assert all(max(batch) - min(batch) < 16 for batch in sampler)
    evaluation = NumericBatchSampler(data, 8)
    first = list(evaluation)
    evaluation.set_epoch(10)
    assert first == list(evaluation)
    assert all(max(batch) - min(batch) < 8 for batch in evaluation)
    assert evaluation.padding_fraction() < .05
    assert len(NumericBatchSampler(MetadataOnly([]))) == 0


@pytest.mark.parametrize('kwargs', [{'batch_size': 0}, {'batch_size': True}, {'seed': -1}, {'shuffle': 1}])
def test_sampler_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        NumericBatchSampler(MetadataOnly([]), **kwargs)


def sample(size, text, color=(255, 128, 0)):
    return Image.new('RGB', input_size(size), color), {'size': size, 'text': text}


def test_collation_and_model_loss():
    samples = [sample((12, 6), '007'), sample((23, 8), '-05'), sample((19, 7), '1:11')]
    batch = collate_numeric(samples)
    assert batch.images.shape == (3, 3, 8, 23)
    assert batch.images.dtype == torch.float32 and batch.widths.dtype == torch.int64
    assert batch.widths.tolist() == [16, 23, 22]
    assert batch.texts == ('007', '-05', '1:11')
    assert batch.records == tuple(record for _, record in samples)
    torch.testing.assert_close(batch.images[0, :, 0, 0], torch.tensor([1., 128/255, 0.]))
    assert torch.count_nonzero(batch.images[0, :, :, 16:]) == 0
    assert batch.padding_fraction == pytest.approx(1 - 61/69)
    moved = batch.to('cpu')
    assert moved.widths is batch.widths and moved.records is batch.records
    model = NumericCTCNet()
    logits = model(moved.images, moved.widths)
    loss = ctc_loss(logits, moved.texts, moved.widths)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert len(decode_greedy(logits, moved.widths)) == 3
    for i, width in enumerate(batch.widths.tolist()):
        with torch.no_grad():
            separate = model(batch.images[i:i+1, :, :, :width])
        torch.testing.assert_close(logits[i:i+1, :width], separate, atol=1e-6, rtol=1e-4)


@pytest.mark.parametrize('samples', [[], [sample((20, 8), '7'), sample((20, 9), '7')],
    [(Image.new('L', (20, 8)), {'size': (20, 8), 'text': '7'})],
    [(Image.new('RGB', (20, 8)), {'size': (21, 8), 'text': '7'})],
    [sample((2, 8), '111')], [sample((20, 8), 'a')]])
def test_collation_rejects_invalid_samples(samples):
    with pytest.raises(ValueError):
        collate_numeric(samples)


def write_dataset(root):
    counts = {'train': 5, 'val': 2, 'test': 0}
    root.mkdir()
    (root / 'dataset.json').write_text(json.dumps({'schema_version': 1, 'counts': counts}))
    for split, count in counts.items():
        directory = root / split
        (directory / 'images').mkdir(parents=True)
        records = []
        for i in range(count):
            width, height = (20 + i, 6 if i % 2 else 12)
            identity = f'{i:06d}'
            image = f'images/{identity}.png'
            Image.new('RGB', (width, height), (i * 20, 128, 255)).save(directory / image)
            records.append({'id': identity, 'image': image, 'split': split, 'style': 'microsoft',
                'component': 'mine_counter', 'text': '7', 'value': 7, 'size': [width, height],
                'box': [0, 0, width, height], 'characters': [{'character': '7', 'index': 0,
                'slot_box': [0, 0, 8, height], 'ink_box': [1, 0, 5, 5]}],
                'source': {'crop': [0, 0, width, height], 'captured_size': [width, height]},
                'attempts': 1, 'rejections': {}})
        (directory / 'annotations.jsonl').write_text(''.join(json.dumps(record) + '\n' for record in records))


@pytest.mark.parametrize('workers', [0, 2])
def test_real_png_loader(tmp_path, workers):
    root = tmp_path / 'data'
    write_dataset(root)
    for split in ('train', 'val', 'test'):
        dataset = NumericDataset(root, split)
        loader = make_numeric_loader(dataset, batch_size=2, workers=workers)
        assert loader.batch_sampler.shuffle == (split == 'train')
        assert loader.persistent_workers == (workers > 0)
        for epoch in range(2):
            loader.batch_sampler.set_epoch(epoch)
            ids = []
            for batch in loader:
                ids.extend(record['id'] for record in batch.records)
                assert batch.texts == ('7',) * batch.num_samples
            assert sorted(ids) == [f'{i:06d}' for i in range(len(dataset))]
        del loader
