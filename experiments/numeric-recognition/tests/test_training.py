"""Training metrics, scheduler and completed-epoch run persistence."""

from dataclasses import replace
import math
from pathlib import Path

import pytest
import torch

from numeric_recognition.checkpoints import load_model_from_checkpoint, read_checkpoint, save_checkpoint
from numeric_recognition.config import preset
from numeric_recognition.experiment import fit
from numeric_recognition.metrics import SequenceMetrics, align_text, displayed_value
from numeric_recognition.scheduler import UpdateScheduler
from numeric_recognition.training import select_device
from test_training_data import write_dataset


def config(tmp_path, **kwargs):
    if 'epochs' in kwargs:
        kwargs.setdefault('cosine_t_max', kwargs['epochs'])
    return preset('smoke', tmp_path / 'data', tmp_path / 'run', device='cpu', **kwargs)


@pytest.mark.parametrize('target,prediction,errors', [('122', '12', 1), ('007', '7', 2),
    ('-05', '05', 1), ('1:11', '1:12', 1), ('', '123', 3), ('123', '', 3), ('123', '321', 2),
    ('111', '111', 0)])
def test_alignment(target, prediction, errors):
    pairs = align_text(target, prediction)
    assert ''.join(a for a, _ in pairs) == target
    assert ''.join(b for _, b in pairs) == prediction
    assert sum(a != b for a, b in pairs) == errors


def test_metrics():
    metrics = SequenceMetrics()
    record = {'component': 'mine_counter', 'style': 'classic'}
    metrics.update('007', '7', record)
    metrics.update('123', '124', record)
    metrics.update('7', '77', record)
    metrics.update('0', '', record)
    metrics.update('1:05', '01:05', {'component': 'timer', 'style': 'microsoft'})
    result = metrics.to_dict()
    assert result['samples'] == 5 and result['correct_sequences'] == 0
    assert result['numeric_value_accuracy'] == 2/5
    assert result['invalid_value_predictions'] == 1
    assert result['reference_characters'] == 12
    assert result['cer'] == 6/12
    assert (result['insertions'], result['deletions'], result['substitutions']) == (2, 3, 1)
    assert result['empty_predictions'] == 1
    assert sum(map(sum, result['confusion_matrix'])) == 14


@pytest.mark.parametrize('text,component,style,value', [('007', 'mine_counter', 'classic', 7),
    ('-05', 'mine_counter', 'classic', -5), ('-0', 'mine_counter', 'flat', 0),
    ('999', 'timer', 'windows7', 999), ('1:05', 'timer', 'rounded', 65),
    ('1:60', 'timer', 'microsoft', None), ('1:5', 'timer', 'microsoft', None),
    ('-1', 'timer', 'classic', None), ('1:05', 'mine_counter', 'flat', None),
    ('', 'mine_counter', 'flat', None)])
def test_value(text, component, style, value):
    assert displayed_value(text, component, style) == value


@pytest.mark.parametrize('total,fraction', [(1, .01), (2, .01), (3, .01), (100, 0), (100, .01), (200, .05)])
def test_scheduler(tmp_path, total, fraction):
    cfg = config(tmp_path, warmup_fraction=fraction)
    parameter = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.AdamW([parameter], lr=cfg.learning_rate)
    scheduler = UpdateScheduler(optimizer, cfg, total)
    rates = []
    for i in range(total):
        rates.append(optimizer.param_groups[0]['lr'])
        optimizer.step()
        scheduler.step()
        assert scheduler.completed_updates == i+1
    n = scheduler.warmup_updates
    assert n == min(total-1, math.ceil(total*fraction))
    assert rates[n] == pytest.approx(cfg.learning_rate)
    if n:
        assert rates[0] == pytest.approx(cfg.learning_rate * cfg.warmup_start_factor)
        assert rates[:n+1] == sorted(rates[:n+1])
    assert rates[n:] == sorted(rates[n:], reverse=True)
    if total-n > 1:
        assert rates[-1] == pytest.approx(cfg.cosine_eta_min)
    assert scheduler.rate(total) == pytest.approx(cfg.cosine_eta_min)
    scheduler.step()
    assert scheduler.completed_updates == total + 1


def test_scheduler_resume_and_constant(tmp_path):
    cfg = config(tmp_path, scheduler='none', warmup_fraction=0)
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.AdamW([p])
    first = UpdateScheduler(opt, cfg, 7)
    first.step()
    second = UpdateScheduler(opt, cfg, 7)
    second.load_state_dict(first.state_dict())
    assert second.completed_updates == 1
    assert all(second.rate(i) == cfg.learning_rate for i in range(7))
    with pytest.raises(ValueError, match='differ'):
        second.load_state_dict({**first.state_dict(), 'total_updates': 9})


def test_fit_resume_and_inference(tmp_path):
    cfg = config(tmp_path, epochs=3, batch_size=2)
    write_dataset(Path(cfg.dataset_root))
    # Test split isn't required or opened during training.
    (Path(cfg.dataset_root) / 'test' / 'annotations.jsonl').unlink()
    full = fit(cfg, progress=False)
    interrupted = replace(cfg, run_dir=str(tmp_path / 'interrupted'))
    def stop(row):
        assert row['epoch'] == 1
        raise InterruptedError('simulated notebook interruption')
    with pytest.raises(InterruptedError):
        fit(interrupted, progress=False, on_epoch=stop)
    assert read_checkpoint(Path(interrupted.run_dir) / 'last.pt')['epoch'] == 1
    # Simulate interruption between last and best publication.
    (Path(interrupted.run_dir) / 'best.pt').unlink()
    resumed = fit(interrupted, resume=True, progress=False)
    assert full == resumed
    a = read_checkpoint(Path(cfg.run_dir) / 'last.pt')
    b = read_checkpoint(Path(interrupted.run_dir) / 'last.pt')
    assert a['scheduler_state'] == b['scheduler_state']
    assert a['scheduler_state']['completed_updates'] == 9
    for name in a['model_state']:
        torch.testing.assert_close(a['model_state'][name], b['model_state'][name], rtol=0, atol=0)
    for x, y in zip(a['history'], b['history'], strict=True):
        for split in ('train', 'validation'):
            for key in ('mean_loss', 'sequence_accuracy', 'cer', 'padding_fraction', 'last_learning_rate'):
                assert x[split][key] == y[split][key]
    assert a['history'][0]['train']['samples'] == 5
    assert a['history'][0]['validation']['samples'] == 2
    assert a['history'][0]['validation']['optimizer_updates'] == 0
    assert a['history'][0]['train']['first_learning_rate'] == pytest.approx(.0001)
    assert a['history'][-1]['train']['last_learning_rate'] == pytest.approx(.00001)
    best = read_checkpoint(Path(cfg.run_dir) / 'best.pt')
    assert best['epoch'] == a['best_epoch']
    # Portable inference does not require dataset files or original absolute paths.
    best['config']['dataset_root'] = '/Users/other/project/datasets/development'
    best['config']['run_dir'] = '/Users/other/project/runs/development'
    path = tmp_path / 'portable.pt'
    save_checkpoint(path, best)
    loaded = load_model_from_checkpoint(path, device='cpu')
    assert not loaded.model.training
    assert loaded.model(torch.zeros(1, 3, 12, 20)).shape == (1, 20, 13)
    with pytest.raises(FileExistsError):
        fit(cfg, progress=False)
    # Content change must be detected even with same shape and filenames.
    path = Path(cfg.dataset_root) / 'train' / 'images' / '000000.png'
    from PIL import Image
    Image.new('RGB', (20, 12), 'red').save(path)
    with pytest.raises(ValueError, match='dataset contents'):
        fit(cfg, resume=True, progress=False)


def test_early_stopping(tmp_path, monkeypatch):
    cfg = config(tmp_path, epochs=5, batch_size=2, patience=1)
    write_dataset(Path(cfg.dataset_root))
    from numeric_recognition import experiment
    original = experiment.run_epoch
    def constant_validation(*args, **kwargs):
        result = original(*args, **kwargs)
        if kwargs.get('optimizer') is None:
            result['sequence_accuracy'] = 0.
        return result
    monkeypatch.setattr(experiment, 'run_epoch', constant_validation)
    summary = fit(cfg, progress=False)
    assert summary['epochs_completed'] == 2
    assert summary['best_epoch'] == 1 and summary['stopped_early']
    assert fit(cfg, resume=True, progress=False) == summary


def test_device():
    assert select_device('cpu') == torch.device('cpu')
    if not torch.cuda.is_available():
        with pytest.raises(ValueError, match='CUDA'):
            select_device('cuda')
    if not torch.backends.mps.is_available():
        with pytest.raises(ValueError, match='MPS'):
            select_device('mps')


def test_epoch_loss_weighting_and_validation(tmp_path):
    from numeric_recognition.data import make_numeric_loader
    from numeric_recognition.dataset.loader import NumericDataset
    from numeric_recognition.loss import ctc_loss
    from numeric_recognition.models import NumericCTCNet
    from numeric_recognition.training import run_epoch
    cfg = config(tmp_path, batch_size=2)
    write_dataset(Path(cfg.dataset_root))
    loader = make_numeric_loader(NumericDataset(cfg.dataset_root, 'train'), batch_size=2, shuffle=False)
    model = NumericCTCNet().eval()
    loss_sum = 0.
    with torch.no_grad():
        for batch in loader:
            logits = model(batch.images, batch.widths)
            losses = ctc_loss(logits, batch.texts, batch.widths, reduction='none')
            loss_sum += sum(loss.item() / len(text) for loss, text in zip(losses, batch.texts, strict=True))
    result = run_epoch(model, loader, torch.device('cpu'))
    assert result['mean_loss'] == pytest.approx(loss_sum / 5)
    assert result['optimizer_updates'] == 0
    assert result['batches'] == 3
    assert result['padding_fraction'] == pytest.approx(loader.batch_sampler.padding_fraction())
    assert all(p.grad is None for p in model.parameters())


def test_nonfinite_loss_does_not_advance_scheduler(tmp_path, monkeypatch):
    from numeric_recognition import training
    from numeric_recognition.data import make_numeric_loader
    from numeric_recognition.dataset.loader import NumericDataset
    from numeric_recognition.models import NumericCTCNet
    cfg = config(tmp_path)
    write_dataset(Path(cfg.dataset_root))
    loader = make_numeric_loader(NumericDataset(cfg.dataset_root, 'train'), batch_size=2)
    model = NumericCTCNet()
    optimizer = torch.optim.AdamW(model.parameters())
    scheduler = UpdateScheduler(optimizer, cfg, len(loader))
    monkeypatch.setattr(training, 'ctc_loss', lambda *args: torch.tensor(float('nan')))
    with pytest.raises(FloatingPointError, match='Nonfinite'):
        training.run_epoch(model, loader, torch.device('cpu'), optimizer=optimizer, scheduler=scheduler)
    assert scheduler.completed_updates == 0
    assert not optimizer.state
