"""Batch sizing for local cell encoders shared by incremental inference and preparation."""
from dataclasses import dataclass
from typing import Literal

import torch


ENCODER_BATCH_BUCKETS = (16, 32, 64, 128, 256)


@dataclass(frozen=True)
class EncoderBatchPolicy:
    """Use native batches or round up to the smallest fitting configured bucket.

    Empty updates, cache initialization and requests above the last bucket
    never require padding. The tuple keeps a submitted policy immutable.
    """
    mode: Literal['native', 'bucketed'] = 'bucketed'
    buckets: tuple[int, ...] = ENCODER_BATCH_BUCKETS

    def __post_init__(self):
        if self.mode not in ('native', 'bucketed'):
            raise ValueError('Expected native or bucketed encoder batch policy')
        if (not isinstance(self.buckets, tuple) or not self.buckets
                or any(type(n) is not int or n <= 0 for n in self.buckets)
                or any(a >= b for a, b in zip(self.buckets, self.buckets[1:]))):
            raise ValueError('Encoder buckets must be a nonempty tuple of strictly increasing positive integers')

    @property
    def active_buckets(self) -> tuple[int, ...]:
        return self.buckets if self.mode == 'bucketed' else ()

    def bucket_for(self, requested: int) -> int | None:
        if type(requested) is not int or requested < 0:
            raise ValueError('Requested encoder inputs must be a nonnegative integer')
        if requested == 0 or self.mode == 'native':
            return None
        return next((n for n in self.buckets if n >= requested), None)


_BUCKETED = EncoderBatchPolicy()
_NATIVE = EncoderBatchPolicy('native')


def resolve_batch_policy(device, policy: EncoderBatchPolicy | None = None) -> EncoderBatchPolicy:
    if policy is None:
        return _BUCKETED if torch.device(device).type == 'mps' else _NATIVE
    if not isinstance(policy, EncoderBatchPolicy):
        raise TypeError('Expected an EncoderBatchPolicy')
    return policy


def encode_batch(loaded, inputs):
    """Run an already prepared physical batch under the caller's inference mode."""
    encode = loaded.model.encode_cells if loaded.spec.is_adaptive else loaded.model.encoder
    return encode(inputs)
