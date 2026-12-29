import json
from dataclasses import replace
from collections import Counter

import numpy as np
import pytest
import torch

from synthetic_scenes.sampling.constants.appearance.font import FONT_POOL_ELIGIBILITY, FONT_POOLS

from cell_recognition.content_runs import evaluate_content_run, run_content_experiment
from cell_recognition.content_training import ContentConfig, make_content_loader
from cell_recognition.data.atlases import AtlasDataset, collate_atlases
from cell_recognition.dataset import atlases
from cell_recognition.dataset.generation_config import GenerationConfig
from cell_recognition.dataset.generator import generate_dataset
from cell_recognition.dataset.loader import BoardDataset
from cell_recognition.labels import CONTENT_CLASSES, VISIBLE_CLASSES


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    root = tmp_path_factory.mktemp("boards")
    generate_dataset(root, GenerationConfig(policy="safe", train=2, val=1, test=1, progress=False))
    return BoardDataset(root, "train")


def test_rectangular_slots(tmp_path):
    packer = atlases._Packer(tmp_path, 17, 10)
    images = np.arange(5 * 4 * 6 * 3, dtype=np.uint8).reshape(5, 4, 6, 3)
    for i, rgb in enumerate(images):
        packer.add(rgb, dict(visible=i, content=i))
    packer.flush((4, 6))
    source = AtlasDataset.__new__(AtlasDataset)
    source.root, source.atlases = tmp_path, packer.atlases
    assert [a["count"] for a in source.atlases] == [4, 1]
    batch = collate_atlases([source[0], source[1]])
    assert torch.equal(batch.images, torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255)
    assert batch.content.tolist() == list(range(5))


def test_generation_and_training(tmp_path, reference):
    root = tmp_path / "atlas"
    options = dict(cells=128, workers=1, width=96, height=80, progress=False)
    manifest = atlases.generate_atlases(root, reference.root, **options)
    other = atlases.generate_atlases(tmp_path / "other", reference.root, **(options | {"workers": 2}))
    assert manifest["atlases"] == other["atlases"]
    assert manifest["actual"] == other["actual"]
    dataset = AtlasDataset(root, reference)
    fonts = {family for pool in FONT_POOL_ELIGIBILITY["training"] for family in FONT_POOLS[pool]}
    records = [record for a in dataset.atlases
               for record in json.loads((root / (a["name"] + ".json")).read_text())]
    assert sorted(r["index"] for r in records) == list(range(128))
    sampled = {r["font"] for r in records if r["font"]}
    assert len(sampled) > 1 and sampled <= fonts
    assert len({r["style"] for r in records}) > 1
    config = ContentConfig(reference.root, tmp_path / "run", atlas_root=root, device="cpu", epochs=1)
    loader = make_content_loader(dataset, config, training=True)
    sizes, visible, content = Counter(), Counter(), Counter()
    for batch in loader:
        h, w = batch.images.shape[-2:]
        sizes[f"{h}x{w}"] += len(batch.images)
        visible.update(VISIBLE_CLASSES[i] for i in batch.visible.tolist())
        content.update(CONTENT_CLASSES[i] for i in batch.content.tolist())
    assert sizes == manifest["actual"]["resolution"]
    assert visible == Counter(manifest["actual"]["visible"])
    assert content == Counter(manifest["actual"]["content"])
    assert content["none"] == visible["hidden"] + visible["revealed_empty"]
    first = run_content_experiment(config)
    assert first["history"][0]["train"]["cells"] == 128
    assert first["dataset"]["atlas_train"]["cells"] == 128
    resumed = run_content_experiment(replace(config, epochs=2), resume=True)
    assert resumed["completed_epochs"] == 2
    assert evaluate_content_run(config.run_dir, split="test", device="cpu")["cells"] > 0
    (root / "0000000.json").write_text("[]")
    with pytest.raises(ValueError, match="Corrupt"):
        dataset[0]
    with pytest.raises(ValueError, match="Incompatible"):
        run_content_experiment(config, resume=True)


def test_retry_bound(monkeypatch):
    def reject(**kwargs):
        raise atlases.SourceRejected("rejected", reason="style")

    monkeypatch.setattr(atlases, "generate_source", reject)
    with pytest.raises(atlases.GenerationExhaustedError, match="2 attempts"):
        atlases._generate(dict(index=0, state=1, pitch=16), config=GenerationConfig(max_attempts=2))
