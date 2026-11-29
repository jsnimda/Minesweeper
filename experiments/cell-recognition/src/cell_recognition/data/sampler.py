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
    memory. Planning reads validated annotations once and keeps only cell counts.
    """

    def __init__(
        self,
        dataset: BoardDataset,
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
        self.cell_counts = tuple(
            metadata.rows * metadata.columns
            for metadata in (dataset.load_metadata(index) for index in range(len(dataset)))
        )

    def set_epoch(self, epoch: int) -> None:
        """Select the epoch's reproducible order; unshuffled order stays fixed."""
        if type(epoch) is not int or epoch < 0:
            raise ValueError("epoch must be a nonnegative integer")
        self.epoch = epoch

    def __iter__(self) -> Iterator[list[int]]:
        order = list(range(len(self.cell_counts)))
        if self.shuffle:
            random.Random(self.seed + self.epoch).shuffle(order)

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
    """Build a CPU data pipeline, shuffling the training split by default."""
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    sampler = CellBudgetBatchSampler(
        dataset.dataset, cell_budget,
        shuffle=dataset.dataset.split == "train" if shuffle is None else shuffle,
        seed=seed,
    )
    return DataLoader(
        dataset, batch_sampler=sampler,
        collate_fn=collate_native_boards if isinstance(dataset, NativeBoardDataset) else collate_boards,
        num_workers=workers, generator=torch.Generator(device="cpu").manual_seed(seed),
    )
