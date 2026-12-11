"""Metadata-only exact-height and nearby-width batch planning."""

from collections.abc import Iterator
import random

import torch
from torch.utils.data import DataLoader, Sampler

from ..dataset.crops import input_size
from ..dataset.loader import NumericDataset
from .batch import collate_numeric


class NumericBatchSampler(Sampler[list[int]]):
    """Sort by width within each height, shuffle within two-batch windows.

    Every sample is visited once, including partial batches. The epoch length
    is independent of shuffling; the planned optimizer step count is stable.
    The sample budget is not a bound on GPU memory or padded image pixels.
    """

    def __init__(self, dataset: NumericDataset, batch_size: int = 128, *,
                 shuffle: bool = False, seed: int = 42) -> None:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if type(shuffle) is not bool:
            raise ValueError("shuffle must be a boolean")
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        self.sizes = tuple(input_size(record["size"]) for record in dataset.records)
        buckets: dict[int, list[int]] = {}
        for index, (_, height) in enumerate(self.sizes):
            buckets.setdefault(height, []).append(index)
        self._buckets = tuple(tuple(sorted(buckets[h], key=lambda i: self.sizes[i][0]))
                              for h in sorted(buckets))

    def set_epoch(self, epoch: int) -> None:
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __len__(self) -> int:
        return sum((len(bucket) + self.batch_size - 1) // self.batch_size for bucket in self._buckets)

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        batches = []
        window = self.batch_size * 2
        for bucket in self._buckets:
            # Randomize equal-width ties as well as membership across nearby widths.
            # A stable width sort after a shuffle keeps distant widths separated.
            order = list(bucket)
            if self.shuffle:
                rng.shuffle(order)
                order.sort(key=lambda i: self.sizes[i][0])
            for start in range(0, len(order), window):
                nearby = order[start:start + window]
                if self.shuffle:
                    rng.shuffle(nearby)
                batches.extend(nearby[i:i + self.batch_size] for i in range(0, len(nearby), self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def padding_fraction(self) -> float:
        """Fraction of allocated image pixels that are padding in this epoch."""
        actual = allocated = 0
        for batch in self:
            sizes = [self.sizes[i] for i in batch]
            height = sizes[0][1]
            actual += height * sum(w for w, _ in sizes)
            allocated += height * len(batch) * max(w for w, _ in sizes)
        return 1. - actual / allocated if allocated else 0.


def make_numeric_loader(dataset: NumericDataset, *, batch_size: int = 128,
                        shuffle: bool | None = None, seed: int = 42,
                        workers: int = 0, pin_memory: bool = False) -> DataLoader:
    """Construct a loader over validated, already-preprocessed numeric crops."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    if type(pin_memory) is not bool:
        raise ValueError("pin_memory must be a boolean")
    sampler = NumericBatchSampler(dataset, batch_size, shuffle=dataset.directory.name == "train"
                                  if shuffle is None else shuffle, seed=seed)
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_numeric,
                      num_workers=workers, pin_memory=pin_memory,
                      multiprocessing_context="spawn" if workers else None,
                      persistent_workers=workers > 0,
                      generator=torch.Generator(device="cpu").manual_seed(seed))
