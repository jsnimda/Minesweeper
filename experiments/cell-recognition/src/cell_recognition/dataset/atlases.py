"""Independent Safe training cells, packed only after capture and extraction."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image

from synthetic_scenes.assets import prepare_generation_assets
from synthetic_scenes.color.palette import SearchExhausted
from synthetic_scenes.generation import export_directory, worker_pool, write_json
from synthetic_scenes.source_rejection import SourceRejected

from ..extraction import extract_cells
from ..labels import VISIBLE_CLASSES, CONTENT_CLASSES, encode_cell_targets
from .constants import ATLAS_FORMAT
from .generation_config import GenerationConfig
from .generator import _manifest, GenerationExhaustedError
from .loader import BoardDataset
from .schema import extraction_size, label_contract, source_input_size
from .source import generate_source

CONTENT = encode_cell_targets([list(range(len(VISIBLE_CLASSES)))]).content[0].tolist()


def _distribution(visible, sizes):
    content = Counter()
    for state, count in enumerate(visible):
        content[CONTENT[state]] += count
    return {
        "visible": dict(zip(VISIBLE_CLASSES, visible, strict=True)),
        "content": {name: content[i] for i, name in enumerate(CONTENT_CLASSES)},
        "resolution": {f"{h}x{w}": count for (h, w), count in sorted(sizes.items())},
    }


def _reference(source):
    visible = np.zeros(len(VISIBLE_CLASSES), dtype=np.int64)
    sizes = Counter()
    pitches = Counter()
    for index in range(len(source)):
        metadata = source.load_metadata(index)
        visible += np.bincount(metadata.visible.ravel(), minlength=len(visible))
        sizes[source_input_size(metadata.annotation["source"])] += metadata.visible.size
        pitch = metadata.annotation["provenance"]["pitch_sampling"]["requested_pitch"]
        pitches[pitch] += metadata.visible.size
    if not visible.sum():
        raise ValueError("Empty reference training split")
    return visible.tolist(), sizes, pitches


def _targets(counts, total, seed):
    # Largest remainder allocation preserves the two visible variants of none.
    quotas = [divmod(n * total, sum(counts)) for n in counts]
    counts = [q for q, _ in quotas]
    order = sorted(range(len(counts)), key=lambda i: quotas[i][1], reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    targets = np.repeat(np.arange(len(counts), dtype=np.uint8), counts)
    np.random.default_rng(seed).shuffle(targets)
    return targets


def _generate(task, *, config):
    index, state = task["index"], task["state"]
    for attempt in range(config.max_attempts):
        try:
            image, annotations, provenance = generate_source(
                split="train", index=index, attempt=attempt, config=config, target_state=state,
                target_pitch=task["pitch"])
            board = annotations["boards"][0]
            height = width = extraction_size(*provenance["final_pitch"])
            result = extract_cells(np.asarray(image), board["x_edges"], board["y_edges"],
                                   output_height=height, output_width=width,
                                   extraction_method="hybrid", cells=[(2, 2)])
            if not result.valid.item():
                continue
            if board["cell_states"][2][2] != state:
                raise ValueError("Renderer changed target state")
            appearance = provenance["requested_scene"]["windows"][0]["content"]["appearance"]
            return result.images.reshape(height, width, 3), {
                "index": index, "attempt": attempt, "visible": state, "content": CONTENT[state],
                "style": appearance["style"], "font": appearance.get("font_family"),
                "requested_pitch": task["pitch"], "pitch": provenance["final_pitch"],
            }
        except (SourceRejected, SearchExhausted):
            continue
    raise GenerationExhaustedError(f"Cell {index} exhausted {config.max_attempts} attempts")


class _Packer:
    def __init__(self, root, width, height):
        self.root = root
        self.width = width
        self.height = height
        self.pending = {}
        self.atlases = []
        self.sizes = Counter()
        self.visible = Counter()

    def add(self, rgb, record):
        h, w = size = rgb.shape[:2]
        columns, rows = self.width // w, self.height // h
        if not columns or not rows:
            raise ValueError(f"Cell {size} exceeds atlas dimensions")
        bucket = self.pending.setdefault(size, [])
        bucket.append((rgb, record))
        self.sizes[size] += 1
        self.visible[record["visible"]] += 1
        if len(bucket) == rows * columns:
            self.flush(size)

    def flush(self, size):
        bucket = self.pending.pop(size)
        h, w = size
        columns = min(len(bucket), self.width // w)
        rows = (len(bucket) + columns - 1) // columns
        image = Image.new("RGB", (columns * w, rows * h))
        records = []
        for slot, (rgb, record) in enumerate(bucket):
            row, col = divmod(slot, columns)
            image.paste(Image.fromarray(rgb), (col * w, row * h))
            records.append(record)
        name = f"{len(self.atlases):07d}"
        png = self.root / f"{name}.png"
        image.save(png, compress_level=1)
        metadata = self.root / f"{name}.json"
        metadata.write_text(json.dumps(records, separators=(",", ":")), encoding="utf-8")
        self.atlases.append(dict(name=name, height=h, width=w, columns=columns, count=len(records),
                                 rgb_sha256=sha256(png.read_bytes()).hexdigest(),
                                 records_sha256=sha256(metadata.read_bytes()).hexdigest()))


def generate_atlases(destination, reference, *, cells=4721040, seed=20261229, workers=1,
                     width=512, height=512, progress=True, max_attempts=128):
    if any(type(n) is not int or n <= 0 for n in (cells, width, height)):
        raise ValueError("Expected positive cell count and atlas dimensions")
    source = BoardDataset(reference, "train")
    if source.manifest["generation_config"].get("policy") != "safe":
        raise ValueError("Expected a Safe board reference")
    if seed == source.config.seed:
        raise ValueError("Use an independent generation seed")
    config = GenerationConfig(policy="safe", train=cells, val=0, test=0, seed=seed, workers=workers, progress=progress,
                              max_attempts=max_attempts)
    root = Path(destination).resolve()
    with export_directory(root):
        prepare_generation_assets()
        visible, sizes, pitches = _reference(source)
        targets = _targets(visible, cells, seed)
        weights = np.array(list(pitches.values()))
        sampled = np.random.default_rng(seed + 1).choice(list(pitches), cells, p=weights / weights.sum())
        packer = _Packer(root, width, height)
        tasks = (dict(split="train", index=i, state=int(state), pitch=float(pitch))
                 for i, (state, pitch) in enumerate(zip(targets, sampled, strict=True)))
        with worker_pool(workers, _generate, config=config) as collect:
            with collect(tasks, split="train", count=cells, unit="cell", progress=progress) as results:
                for rgb, record in results:
                    packer.add(rgb, record)
        for size in list(packer.pending):
            packer.flush(size)
        actual = [packer.visible[i] for i in range(len(VISIBLE_CLASSES))]
        manifest = dict(format=ATLAS_FORMAT, split="train", labels=label_contract(), cells=cells,
                        seed_stream="content-atlas", neighborhood=[5, 5], target=[2, 2],
                        pitch_sampling="reference_train_cell_weighted",
                        max_width=width, max_height=height, extraction="hybrid",
                        reference_sha256=sha256((source.root / "dataset.json").read_bytes()).hexdigest(),
                        reference_name=source.manifest["dataset_name"],
                        reference=_distribution(visible, sizes), actual=_distribution(actual, packer.sizes),
                        generation_config=config.to_dict(), provenance=_manifest(root, config)["provenance"],
                        atlases=packer.atlases)
        write_json(root / "dataset.json", manifest)
    return manifest
