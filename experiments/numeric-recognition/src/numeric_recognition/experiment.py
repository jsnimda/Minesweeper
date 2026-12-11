"""Train and persist numeric recognition runs at completed epoch boundaries."""

from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
import fcntl

import torch
from tqdm.auto import tqdm

from .checkpoints import (CHECKPOINT_VERSION, label_contract, preprocessing_contract, read_checkpoint,
                          save_checkpoint, write_json)
from .config import TrainingConfig, same_training_settings
from .data import make_numeric_loader
from .dataset.loader import NumericDataset
from .models import NumericCTCNet
from .scheduler import UpdateScheduler
from .training import run_epoch, seed_training, select_device


def dataset_identity(train, validation):
    """Hash descriptor, manifests and image contents of supervised splits only."""
    if train.descriptor != validation.descriptor:
        raise ValueError('Dataset descriptor changed during loading')
    digest = sha256()
    def add(path):
        name = path.relative_to(train.root).as_posix().encode('utf-8')
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, 'big') + name + len(data).to_bytes(8, 'big') + data)
    add(train.root / 'dataset.json')
    for dataset in (train, validation):
        add(dataset.directory / 'annotations.jsonl')
        for record in dataset.records:
            add(dataset.directory / record['image'])
    return {'sha256': digest.hexdigest(), 'split_counts': {'train': len(train), 'val': len(validation)}}


def format_epoch(row, total_epochs):
    """One persistent summary per completed epoch (CLI and notebook)."""
    train, val = row['train'], row['validation']
    alignment = '' if train.get('mean_alignment_loss') is None else (
        f" | align {train['mean_alignment_loss']:.4f}/{val['mean_alignment_loss']:.4f}"
        f" | objective {train['mean_objective']:.4f}/{val['mean_objective']:.4f}")
    mark = ' *best' if row['improved'] else ''
    return (f"Epoch {row['epoch']}/{total_epochs} | CTC loss {train['mean_loss']:.4f}/{val['mean_loss']:.4f}"
            f" | sequence accuracy {train['sequence_accuracy']:.2%}/{val['sequence_accuracy']:.2%}"
            f" | CER {train['cer']:.2%}/{val['cer']:.2%}{alignment}"
            f" | lr {train['last_learning_rate']:.3g}"
            f" | duration {train['elapsed_seconds'] + val['elapsed_seconds']:.1f}s"
            f" | no improvement {row['epoch'] - row['best_epoch']}{mark} (train/val)")


def fit(config: TrainingConfig, *, resume=False, progress=True,
        on_epoch: Callable[[dict], None] | None = None) -> dict:
    """Run training, or resume the same run from its last completed epoch.

    Resume permits increasing epochs only, preserving the schedule and train/val content. No stochastic model
    layers or image transforms are used; sampler order is derived from epoch.
    Mid-epoch recovery is not supported. Test data is never opened here.
    """
    device = select_device(config.device)
    train = NumericDataset(config.dataset_root, config.train_split)
    validation = NumericDataset(config.dataset_root, config.validation_split)
    if not len(train) or not len(validation):
        raise ValueError('Training requires nonempty train and validation splits')
    identity = dataset_identity(train, validation)
    directory = Path(config.run_dir)
    directory.mkdir(parents=True, exist_ok=resume)
    with (directory / '.training.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('Training run is already active') from exc
        return _fit(config, directory, train, validation, identity, device, resume, progress, on_epoch)


def _fit(config, directory, train, validation, identity, device, resume, progress, on_epoch):
    seed_training(config.seed)
    train_loader = make_numeric_loader(train, batch_size=config.batch_size, shuffle=config.train_shuffle,
                                       seed=config.seed, workers=config.workers, pin_memory=device.type == 'cuda')
    val_loader = make_numeric_loader(validation, batch_size=config.batch_size, shuffle=config.validation_shuffle,
                                     seed=config.seed, workers=config.workers, pin_memory=device.type == 'cuda')
    model = NumericCTCNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    scheduler = UpdateScheduler(optimizer, config, len(train_loader) * config.cosine_t_max)
    history = []
    best_epoch, best_metric = 0, -1.
    last_path, best_path = directory / 'last.pt', directory / 'best.pt'
    if resume:
        saved = read_checkpoint(last_path)
        if (saved['kind'] != 'last' or not same_training_settings(saved['config'], config.to_dict(), ignore_epochs=True)
                or config.epochs < saved['config']['epochs'] or saved['dataset'] != identity):
            raise ValueError('Resume requires the same training configuration and dataset contents')
        if saved['resolved_device'] != str(device):
            raise ValueError('Resume requires the same resolved device')
        if (config.epochs > saved['config']['epochs'] and config.patience is not None
                and saved['epoch'] - saved['best_epoch'] >= config.patience):
            raise ValueError('Cannot extend a run that already exhausted its early stopping patience')
        model.load_state_dict(saved['model_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state'])
        scheduler.load_state_dict(saved['scheduler_state'])
        history, best_epoch, best_metric = saved['history'], saved['best_epoch'], saved['best_metric']
        if scheduler.completed_updates != len(history) * len(train_loader):
            raise ValueError('Resume update count differs from completed epochs')
        # Last is authoritative. Repair a missing/stale best only when last is best.
        if best_epoch == len(history):
            save_checkpoint(best_path, {**saved, 'kind': 'best'})
        else:
            best = read_checkpoint(best_path)
            if (best['kind'] != 'best' or best['epoch'] != best_epoch or best['best_metric'] != best_metric
                    or not same_training_settings(best['config'], saved['config'], ignore_epochs=True)
                    or best['config']['epochs'] > saved['config']['epochs'] or best['dataset'] != identity):
                raise ValueError('Best checkpoint does not match last checkpoint')
    # Restore published settings from the authoritative last checkpoint on resume.
    # An extension becomes published only after its first completed epoch.
    write_json(directory / 'config.json', saved['config'] if resume else config.to_dict())
    for epoch in range(len(history) + 1, config.epochs + 1):
        if config.patience is not None and len(history) - best_epoch >= config.patience:
            break
        train_loader.batch_sampler.set_epoch(epoch - 1)
        val_loader.batch_sampler.set_epoch(epoch - 1)
        training = run_epoch(model, train_loader, device, optimizer=optimizer, scheduler=scheduler,
                             gradient_clip_norm=config.gradient_clip_norm, alignment_weight=config.alignment_weight,
                             progress=progress,
                             description=f'Epoch {epoch}/{config.epochs} train')
        validation = run_epoch(model, val_loader, device, alignment_weight=config.alignment_weight,
                               progress=progress, description=f'Epoch {epoch}/{config.epochs} val')
        score = validation['sequence_accuracy']
        improved = score > best_metric
        if improved:
            best_epoch, best_metric = epoch, score
        row = {'epoch': epoch, 'train': training, 'validation': validation,
               'optimizer_updates': scheduler.completed_updates, 'best_epoch': best_epoch, 'improved': improved}
        history.append(row)
        checkpoint = dict(checkpoint_version=CHECKPOINT_VERSION, kind='last', architecture=config.architecture,
                          labels=label_contract(), preprocessing=preprocessing_contract(), config=config.to_dict(),
                          dataset=identity, resolved_device=str(device), epoch=epoch, history=history,
                          selection_metric=config.selection_metric, best_epoch=best_epoch, best_metric=best_metric,
                          model_state=model.state_dict(), optimizer_state=optimizer.state_dict(),
                          scheduler_state=scheduler.state_dict())
        save_checkpoint(last_path, checkpoint)
        if improved:
            save_checkpoint(best_path, {**checkpoint, 'kind': 'best'})
        write_json(directory / 'config.json', config.to_dict())
        write_json(directory / 'history.json', history)
        if on_epoch is not None:
            on_epoch(row)
        elif progress:
            tqdm.write(format_epoch(row, config.epochs))
    write_json(directory / 'history.json', history)
    summary = {'epochs_completed': len(history), 'best_epoch': best_epoch, 'best_metric': best_metric,
               'selection_metric': config.selection_metric, 'optimizer_updates': scheduler.completed_updates,
               'planned_updates': len(train_loader) * config.epochs, 'resolved_device': str(device),
               'stopped_early': len(history) < config.epochs, 'dataset': identity}
    write_json(directory / 'summary.json', summary)
    return summary
