"""Read occupied atlas slots directly, batching across same-size images."""

from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..dataset.constants import ATLAS_FORMAT
from ..dataset.loader import _read_rgb_png
from ..dataset.schema import dedicated_contract
from ..labels import dedicated_targets
from .board import rgb_cells_to_tensor
from .sampler import CellBudgetBatchSampler


class AtlasDataset:
    def __init__(self, root, reference):
        self.root = Path(root)
        path = self.root / "dataset.json"
        if (self.root / "_INCOMPLETE").exists():
            raise ValueError("Incomplete atlas dataset")
        raw = path.read_bytes()
        manifest = json.loads(raw)
        reference_hash = sha256((reference.root / "dataset.json").read_bytes()).hexdigest()
        if (manifest["format"] != ATLAS_FORMAT or manifest["labels"] != dedicated_contract()
                or manifest["split"] != "train" or manifest["extraction"] != "hybrid"
                or manifest["reference_sha256"] != reference_hash):
            raise ValueError("Incompatible atlas dataset or board reference")
        self.atlases = manifest["atlases"]
        self.cells = manifest["cells"]
        if not self.cells or sum(a["count"] for a in self.atlases) != self.cells:
            raise ValueError("Invalid atlas cell count")
        inventory = sha256()
        for index, atlas in enumerate(self.atlases):
            if atlas["name"] != f"{index:07d}" or any(
                    type(atlas[k]) is not int or atlas[k] <= 0 for k in ("count", "columns", "height", "width")):
                raise ValueError("Invalid atlas entry")
            rows = (atlas["count"] + atlas["columns"] - 1) // atlas["columns"]
            if (atlas["columns"] * atlas["width"] > manifest["max_width"]
                    or rows * atlas["height"] > manifest["max_height"]):
                raise ValueError("Atlas exceeds declared dimensions")
            for suffix in ("png", "json"):
                stat = (self.root / f"{atlas['name']}.{suffix}").stat()
                inventory.update(f"{stat.st_size}:{stat.st_mtime_ns}\n".encode())
        self.identity = dict(format=ATLAS_FORMAT, cells=self.cells, manifest_sha256=sha256(raw).hexdigest(),
                             inventory_sha256=inventory.hexdigest(), seed=manifest["generation_config"]["seed"])

    def _read(self, index):
        atlas = self.atlases[index]
        name = atlas["name"]
        count, columns = atlas["count"], atlas["columns"]
        h, w = atlas["height"], atlas["width"]
        rows = (count + columns - 1) // columns
        png = self.root / f"{name}.png"
        records = (self.root / f"{name}.json").read_bytes()
        if (sha256(records).hexdigest() != atlas["records_sha256"]
                or sha256(png.read_bytes()).hexdigest() != atlas["rgb_sha256"]):
            raise ValueError(f"Corrupt atlas {name}")
        labels = json.loads(records)
        if len(labels) != count:
            raise ValueError(f"Wrong slot count in {name}")
        visible = np.array([item["visible"] for item in labels])
        content = np.array([item["content"] for item in labels])
        if any("starting_marker" not in item for item in labels):
            raise ValueError(f"Missing marker metadata in {name}")
        markers = np.array([item["starting_marker"] for item in labels])
        if not np.array_equal(dedicated_targets(visible[None], markers[None])[0], content):
            raise ValueError(f"Invalid content mapping in {name}")
        rgb = _read_rgb_png(png, (columns * w, rows * h))
        slots = rgb.reshape(rows, h, columns, w, 3).transpose(0, 2, 1, 3, 4)
        return slots.reshape(-1, h, w, 3)[:count], visible, content

    def __getitem__(self, index):
        return self._read(index)


def collate_atlases(items):
    images, visible, content = map(np.concatenate, zip(*items))
    return SimpleNamespace(images=rgb_cells_to_tensor(images),
                           visible=torch.as_tensor(visible, dtype=torch.long),
                           content=torch.as_tensor(content, dtype=torch.long),
                           extraction_valid=torch.ones(len(images), dtype=torch.bool))


class AtlasSampler(CellBudgetBatchSampler):
    def __init__(self, source, config):
        self.cell_budget = config.cell_budget
        self.seed = config.sampling_seed
        self.shuffle = config.train_shuffle
        self.epoch = 0
        self.cell_counts = tuple(a["count"] for a in source.atlases)
        buckets = {}
        for i, atlas in enumerate(source.atlases):
            buckets.setdefault((atlas["height"], atlas["width"]), []).append(i)
        self._resolution_buckets = tuple(buckets.values())


def make_atlas_loader(source, config):
    return DataLoader(source, batch_sampler=AtlasSampler(source, config), collate_fn=collate_atlases,
                      num_workers=config.workers, generator=torch.Generator().manual_seed(config.sampling_seed))
