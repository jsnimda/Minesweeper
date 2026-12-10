"""Metadata-only planning for complete-board batches."""

from collections.abc import Iterator
import random

import torch
from torch.utils.data import DataLoader, Sampler

from ..dataset.loader import BoardDataset
from .batch import collate_boards
from .board import TorchBoardDataset
from .native import NativeBoardDataset, collate_native_boards

DEFAULT_CELL_BUDGET = 2048
DEFAULT_SEED = 42


class CellBudgetBatchSampler(Sampler[list[int]]):
    """Greedily pack whole boards under a soft cell budget.

    Oversized boards are emitted alone. The budget does not bound accelerator
    memory. Planning reads validated annotations once, without decoding images.
    Pass an adaptive dataset adapter to group boards by extraction resolution.
    Raw BoardDataset and fixed adapters retain the original packing order.
    """

    def __init__(
        self,
        dataset: BoardDataset | TorchBoardDataset,
        cell_budget: int = DEFAULT_CELL_BUDGET,
        *,
        shuffle: bool = False,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if type(cell_budget) is not int or cell_budget <= 0:
            raise ValueError("cell_budget must be a positive integer")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        self.cell_budget = cell_budget
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0
        adapter = dataset if isinstance(dataset, TorchBoardDataset) else None
        source = adapter.dataset if adapter is not None else dataset
        adaptive = adapter is not None and adapter.extraction_mode == "adaptive"
        counts = []
        buckets: dict[tuple[int, int], list[int]] = {}
        for index in range(len(source)):
            metadata = source.load_metadata(index)
            counts.append(metadata.rows * metadata.columns)
            if adaptive:
                resolution = adapter.resolution_for_metadata(metadata)
                buckets.setdefault(resolution, []).append(index)
        self.cell_counts = tuple(counts)
        # Preserve first-seen bucket order for deterministic evaluation.
        self._resolution_buckets = tuple(tuple(indices) for indices in buckets.values()) if adaptive else None

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch's reproducible order; unshuffled order stays fixed."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        if self._resolution_buckets is None:
            order = list(range(len(self.cell_counts)))
            if self.shuffle:
                rng.shuffle(order)
            yield from self._pack(order)
            return

        batches = []
        for bucket in self._resolution_buckets:
            order = list(bucket)
            if self.shuffle:
                rng.shuffle(order)
            batches.extend(self._pack(order))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

    def _pack(self, order: list[int]) -> Iterator[list[int]]:
        batch = []
        cells = 0
        for index in order:
            count = self.cell_counts[index]
            if batch and cells + count > self.cell_budget:
                yield batch
                batch, cells = [], 0
            batch.append(index)
            cells += count
        if batch:
            yield batch

    def __len__(self) -> int:
        return sum(1 for _ in self)


def make_board_loader(
    dataset: TorchBoardDataset,
    *,
    cell_budget: int = DEFAULT_CELL_BUDGET,
    shuffle: bool | None = None,
    seed: int = DEFAULT_SEED,
    workers: int = 0,
) -> DataLoader:
    """Build a board loader, bucketing adaptive inputs and shuffling train by default."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    sampler = CellBudgetBatchSampler(
        dataset, cell_budget,
        shuffle=dataset.dataset.split == "train" if shuffle is None else shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset, batch_sampler=sampler,
        collate_fn=collate_native_boards if isinstance(dataset, NativeBoardDataset) else collate_boards,
        num_workers=workers, generator=torch.Generator(device="cpu").manual_seed(seed),
    )
