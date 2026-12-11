"""FP32 epoch execution for packed numeric display crops."""

import math
import random
from time import perf_counter

import numpy as np
import torch
from tqdm.auto import tqdm

from .alignment import alignment_loss
from .decoding import decode_greedy
from .loss import ctc_loss
from .metrics import SequenceMetrics


def select_device(requested: str = 'auto') -> torch.device:
    if requested == 'auto':
        requested = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    device = torch.device(requested)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise ValueError('CUDA is unavailable')
        index = torch.cuda.current_device() if device.index is None else device.index
        if index >= torch.cuda.device_count():
            raise ValueError(f'CUDA device {index} is unavailable')
        return torch.device('cuda', index)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS is unavailable')
    if device.type not in ('cpu', 'mps'):
        raise ValueError(f'Unsupported device: {device}')
    return device


def seed_training(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def synchronize(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def run_epoch(model, loader, device, *, optimizer=None, scheduler=None,
              gradient_clip_norm=1., alignment_weight=0., progress=False, description=None) -> dict:
    """Sample-weighted CTC mean, micro CER, pixel-weighted padding and timing.

    PyTorch's CTC mean divides each sample loss by its target length. The
    optimizer uses the mean over the current (possibly partial) batch.
    """
    training = optimizer is not None
    if training != (scheduler is not None):
        raise ValueError('Training requires both optimizer and scheduler')
    model.train(training)
    metrics = SequenceMetrics()
    loss_sum = align_sum = objective_sum = 0.
    batches = updates = actual = allocated = 0
    first_lr = last_lr = None
    grad_sum = grad_max = 0.
    synchronize(device)
    started = perf_counter()
    with torch.set_grad_enabled(training):
        for batch in tqdm(loader, desc=description, disable=not progress, leave=False):
            batch = batch.to(device, non_blocking=device.type == 'cuda')
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch.images, batch.widths)
            loss = ctc_loss(logits, batch.texts, batch.widths)
            value = float(loss.detach())
            if not math.isfinite(value):
                raise FloatingPointError('Nonfinite CTC loss')
            auxiliary = alignment_loss(logits, batch.records, batch.widths) if alignment_weight else None
            objective = loss if auxiliary is None else loss + alignment_weight * auxiliary
            align_value = float(auxiliary.detach()) if auxiliary is not None else 0.
            objective_value = value + alignment_weight * align_value
            if not math.isfinite(objective_value):
                raise FloatingPointError('Nonfinite training objective')
            if training:
                lr = optimizer.param_groups[0]['lr']
                objective.backward()
                norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm,
                                                           error_if_nonfinite=True))
                optimizer.step()
                scheduler.step()
                updates += 1
                first_lr = lr if first_lr is None else first_lr
                last_lr = lr
                grad_sum += norm
                grad_max = max(grad_max, norm)
            for target, predicted, record in zip(batch.texts, decode_greedy(logits, batch.widths),
                                                 batch.records, strict=True):
                metrics.update(target, predicted, record)
            loss_sum += value * batch.num_samples
            align_sum += align_value * batch.num_samples
            objective_sum += objective_value * batch.num_samples
            height = batch.images.shape[2]
            actual += int(batch.widths.sum()) * height
            allocated += batch.num_samples * batch.images.shape[3] * height
            batches += 1
    synchronize(device)
    elapsed = perf_counter() - started
    result = metrics.to_dict()
    result.update(loss_sum=loss_sum, mean_loss=loss_sum / metrics.samples,
                  mean_alignment_loss=align_sum / metrics.samples if alignment_weight else None,
                  mean_objective=objective_sum / metrics.samples, batches=batches,
                  optimizer_updates=updates, valid_pixels=actual, allocated_pixels=allocated,
                  padding_fraction=1 - actual / allocated, elapsed_seconds=elapsed,
                  samples_per_second=metrics.samples / elapsed if elapsed > 0 else None,
                  first_learning_rate=first_lr, last_learning_rate=last_lr,
                  mean_gradient_norm=grad_sum / updates if updates else None,
                  max_gradient_norm=grad_max if updates else None)
    return result
