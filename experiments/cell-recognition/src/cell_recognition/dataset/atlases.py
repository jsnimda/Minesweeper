"""Independent Safe training cells, packed only after capture and extraction."""

from collections import Counter
from dataclasses import asdict, dataclass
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
from ..labels import VISIBLE_CLASSES, DEDICATED_CLASSES, dedicated_targets
from .constants import ATLAS_FORMAT, TARGET_APPEARANCES
from .generation_config import GenerationConfig
from .generator import _manifest, GenerationExhaustedError
from .loader import BoardDataset
from .schema import extraction_size, dedicated_contract, source_input_size
from .source import generate_source

HIDDEN = VISIBLE_CLASSES.index("hidden")
STATES = tuple(HIDDEN if name in ("plain_hidden", "starting_marker") else VISIBLE_CLASSES.index(name)
               for name in TARGET_APPEARANCES)
MARKER = TARGET_APPEARANCES.index("starting_marker")
CONTENT = dedicated_targets([STATES], [np.arange(len(STATES)) == MARKER])[0].tolist()


def _distribution(counts, sizes=None):
    visible = Counter()
    content = Counter()
    for category, count in enumerate(counts):
        visible[STATES[category]] += count
        content[CONTENT[category]] += count
    distribution = {
        "appearance": dict(zip(TARGET_APPEARANCES, counts, strict=True)),
        "visible": {name: visible[i] for i, name in enumerate(VISIBLE_CLASSES)},
        "hidden": {"plain": counts[0], "starting_marker": counts[MARKER]},
        "content": {name: content[i] for i, name in enumerate(DEDICATED_CLASSES)},
    }
    if sizes is not None:
        distribution["resolution"] = {f"{h}x{w}": count for (h, w), count in sorted(sizes.items())}
    return distribution


def _reference(source):
    marked = 0
    visible = np.zeros(len(VISIBLE_CLASSES), dtype=np.int64)
    sizes = Counter()
    pitches = Counter()
    for index in range(len(source)):
        metadata = source.load_metadata(index)
        marked += int(metadata.starting_markers.sum())
        visible += np.bincount(metadata.visible.ravel(), minlength=len(visible))
        sizes[source_input_size(metadata.annotation["source"])] += metadata.visible.size
        pitch = metadata.annotation["provenance"]["pitch_sampling"]["requested_pitch"]
        pitches[pitch] += metadata.visible.size
    if not visible.sum():
        raise ValueError("Empty reference training split")
    counts = [int(visible[state]) for state in STATES]
    counts[0] -= marked
    counts[MARKER] = marked
    return counts, sizes, pitches


def _quotas(counts, total):
    if not total:
        return [0] * len(counts)
    quotas = [divmod(n * total, sum(counts)) for n in counts]
    counts = [q for q, _ in quotas]
    order = sorted(range(len(counts)), key=lambda i: quotas[i][1], reverse=True)
    for i in order[:total - sum(counts)]:
        counts[i] += 1
    return counts


def _targets(weights, total, seed):
    counts = _quotas(weights, total)
    targets = np.repeat(np.arange(len(counts), dtype=np.uint8), counts)
    np.random.default_rng(seed).shuffle(targets)
    return targets, counts


@dataclass(frozen=True)
class ExtractionAugmentation:
    probability: float = 0.50
    max_horizontal: float = 0.05
    max_vertical: float = 0.05

    def __post_init__(self):
        if not 0 <= self.probability <= 1:
            raise ValueError("Augmentation probability must be in [0, 1]")
        if not all(0 <= limit < 0.5 for limit in (self.max_horizontal, self.max_vertical)):
            raise ValueError("Displacement limits must be in [0, 0.5)")

    def select(self, seed, count):
        if not (self.max_horizontal or self.max_vertical):
            return np.zeros(count, dtype=bool)
        rng = np.random.default_rng([seed, 2])
        return rng.random(count) < self.probability


def _extract(image, board, size, jitter, policy):
    x, y = board["x_edges"], board["y_edges"]
    offsets = None
    if jitter is not None:
        left, right = x[2:4]
        top, bottom = y[2:4]
        dx = (right - left) * policy.max_horizontal
        dy = (bottom - top) * policy.max_vertical
        offsets = (jitter * [dx, dx, dy, dy]).tolist()
        left += offsets[0]
        right += offsets[1]
        top += offsets[2]
        bottom += offsets[3]
        if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
            raise ValueError("Invalid augmented extraction rectangle")
        x = [*x[:2], left, right, *x[4:]]
        y = [*y[:2], top, bottom, *y[4:]]
    result = extract_cells(image, x, y, output_height=size, output_width=size,
                           extraction_method="hybrid", cells=[(2, 2)])
    return result, offsets


def _generate(task, *, config, policy=ExtractionAugmentation()):
    index, category = task["index"], task["category"]
    state = STATES[category]
    for attempt in range(config.max_attempts):
        try:
            image, annotations, provenance = generate_source(
                split="train", index=index, attempt=attempt, config=config, target_state=state,
                target_pitch=task["pitch"], target_marker=(category == MARKER))
            board = annotations["boards"][0]
            height = width = extraction_size(*provenance["final_pitch"])
            result, offsets = _extract(np.asarray(image), board, height, task.get("jitter"), policy)
            if not result.valid.item():
                continue
            if board["cell_states"][2][2] != state:
                raise ValueError("Renderer changed target state")
            marker = board["starting_markers"][2][2]
            if marker != (category == MARKER):
                raise ValueError("Renderer changed target starting marker")
            appearance = provenance["requested_scene"]["windows"][0]["content"]["appearance"]
            return result.images.reshape(height, width, 3), {
                "offsets": offsets, "index": index, "attempt": attempt, "visible": state, "content": CONTENT[category],
                "starting_marker": marker, "appearance": TARGET_APPEARANCES[category],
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
        self.categories = Counter()
        self.augmented = 0

    def add(self, rgb, record):
        h, w = size = rgb.shape[:2]
        columns, rows = self.width // w, self.height // h
        if not columns or not rows:
            raise ValueError(f"Cell {size} exceeds atlas dimensions")
        bucket = self.pending.setdefault(size, [])
        bucket.append((rgb, record))
        self.sizes[size] += 1
        self.categories[record["appearance"]] += 1
        self.augmented += record.get("offsets") is not None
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
                     width=512, height=512, progress=True, max_attempts=128, weights=None, augmentation_probability=0.50,
                     max_horizontal=0.05, max_vertical=0.05):
    policy = ExtractionAugmentation(augmentation_probability, max_horizontal, max_vertical)
    if weights is None:
        weights = [1] * len(TARGET_APPEARANCES)
    if (len(weights) != len(TARGET_APPEARANCES) or any(type(w) is not int or w < 0 for w in weights)
            or not sum(weights)):
        raise ValueError("Expected 17 nonnegative integer appearance weights with positive sum")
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
        reference_counts, sizes, pitches = _reference(source)
        targets, quotas = _targets(weights, cells, seed)
        pitch_weights = np.array(list(pitches.values()))
        sampled = np.random.default_rng(seed + 1).choice(list(pitches), cells, p=pitch_weights / pitch_weights.sum())
        packer = _Packer(root, width, height)
        selected = policy.select(seed, cells)
        rng = np.random.default_rng([seed, 3])
        tasks = (dict(split="train", index=i, category=int(category), pitch=float(pitch),
                      jitter=rng.uniform(-1, 1, 4) if selected[i] else None)
                 for i, (category, pitch) in enumerate(zip(targets, sampled, strict=True)))
        with worker_pool(workers, _generate, config=config, policy=policy) as collect:
            with collect(tasks, split="train", count=cells, unit="cell", progress=progress) as results:
                for rgb, record in results:
                    packer.add(rgb, record)
        for size in list(packer.pending):
            packer.flush(size)
        actual = [packer.categories[name] for name in TARGET_APPEARANCES]
        if actual != quotas:
            raise ValueError("Atlas generation missed requested quotas")
        provenance = _manifest(root, config)["provenance"]
        provenance["atlas_target_sampling"] = "weighted_appearance_largest_remainder_v2"
        provenance["neighborhood"] = "conditioned_5x5_minefield_game_v1"
        manifest = dict(format=ATLAS_FORMAT, split="train", labels=dedicated_contract(),
                        appearance_weights=dict(zip(TARGET_APPEARANCES, weights, strict=True)), cells=cells,
                        seed_stream="content-atlas", neighborhood=[5, 5], target=[2, 2],
                        pitch_sampling="reference_train_cell_weighted", reference_pitches=dict(pitches),
                        max_width=width, max_height=height, extraction="hybrid",
                        reference_sha256=sha256((source.root / "dataset.json").read_bytes()).hexdigest(),
                        reference_name=source.manifest["dataset_name"],
                        reference=_distribution(reference_counts, sizes), requested=_distribution(quotas),
                        actual=_distribution(actual, packer.sizes),
                        generation_config=config.to_dict(), provenance=provenance,
                        atlases=packer.atlases)
        manifest["extraction_augmentation"] = asdict(policy) | {
            "offset_order": ["left", "right", "top", "bottom"],
            "offset_units": "captured_pixels",
        }
        manifest["requested"]["augmented"] = int(selected.sum())
        manifest["actual"]["augmented"] = packer.augmented
        write_json(root / "dataset.json", manifest)
    return manifest
