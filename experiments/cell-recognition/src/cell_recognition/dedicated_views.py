"""Bounded notebook diagnostics for dedicated models."""

from collections import Counter
from dataclasses import replace
from html import escape
from random import Random

from IPython.display import HTML, display
from PIL import Image, ImageDraw
import torch

from . import comparison_runs, content_runs, dedicated
from .comparison_training import _forward, _sampling, make_comparison_loader
from .content_training import board_content, make_content_loader
from .data.comparison import PairCategory, SamplingDiagnostics
from .data.native import NativeBoardSample, collate_native_boards, single_board_cells
from .dataset import BoardDataset
from .labels import DEDICATED_CLASSES, VISIBLE_CLASSES
from .notebook_reporting import html_table


def table(headers, rows):
    display(HTML(html_table(headers, rows)))


def history_plot(last, title, series, *, percentage=False, learning_rate=False):
    width, height = 650, 245
    left, right, top, bottom = 65, 625, 40, 195
    epochs = [row["epoch"] for row in last["history"]]
    present = [value for values in series.values() for value in values if value is not None]
    if not present:
        print(f"{title}: unavailable in saved history")
        return
    for split, values in series.items():
        missing = sum(value is None for value in values)
        if missing:
            print(f"{title}: {missing} {split} epoch(s) unavailable; gaps are omitted")
    high = 1.0 if percentage else max(max(present) * 1.1, 0.001)
    x = lambda epoch: (left + right) / 2 if len(epochs) == 1 else left + (right-left)*(epoch-epochs[0])/(epochs[-1]-epochs[0])
    y = lambda value: bottom - (bottom-top)*value/high
    elements = [f'<text x="{left}" y="18" font-weight="bold">{escape(title)}</text>']
    for fraction in (0, .25, .5, .75, 1):
        value = high * fraction
        tick = f"{value:.0%}" if percentage else f"{value:.2g}" if learning_rate else f"{value:.2f}"
        elements.append(f'<path d="M{left},{y(value)} H{right}" stroke="#ddd"/>')
        elements.append(f'<text x="{left-8}" y="{y(value)+4}" text-anchor="end">{tick}</text>')
    stride = max(1, (len(epochs) + 9) // 10)
    ticks = sorted(set(epochs[::stride] + [epochs[-1], last["best_epoch"]]))
    for epoch in ticks:
        elements.append(f'<text x="{x(epoch)}" y="{bottom+18}" text-anchor="middle">{epoch}</text>')
    elements.append(f'<path d="M{x(last["best_epoch"])},{top} V{bottom}" stroke="#559267" stroke-dasharray="4 3"/>')
    elements.append(f'<text x="{left}" y="33" fill="#377850">Best epoch {last["best_epoch"]}</text>')
    for name, color, legend in (("train", "#1758a6", 375), ("validation", "#a84c16", 430), ("context-free", "#603c98", 520)):
        if name not in series:
            continue
        elements.append(f'<text x="{legend}" y="18" fill="{color}">{name}</text>')
        previous = None
        for epoch, value in zip(epochs, series[name], strict=True):
            if value is None:
                previous = None
                continue
            point = (x(epoch), y(value))
            if previous is not None:
                elements.append(f'<path d="M{previous[0]},{previous[1]} L{point[0]},{point[1]}" stroke="{color}"/>')
            elements.append(f'<circle cx="{point[0]}" cy="{point[1]}" r="3" fill="{color}"/>')
            previous = point
    elements.append(f'<text x="{(left+right)/2}" y="{height-5}" text-anchor="middle">Epoch</text>')
    display(HTML(f'<svg viewBox="0 0 {width} {height}" width="{width}" role="img" '
                 f'aria-label="{escape(title)}" style="background:white;font:12px system-ui;fill:#222">{"".join(elements)}</svg>'))


def history(family, run_dir):
    last = dedicated.inspect(family, run_dir)
    rows = last["history"]
    print(last["architecture"], last["config"], last["dataset"])
    comparison = family == "comparison"
    conditioned = last["architecture"] == dedicated.MODEL_C
    groups = {"train": [row["train"] for row in rows],
              "validation": [row["validation"] for row in rows]}
    if comparison:
        groups["validation"] = [row["validation"]["primary"] for row in rows]
        if conditioned:
            groups["context-free"] = [row["validation"]["context_free"] for row in rows]
            table(["Epoch", "Context present (boards)", "Context absent (boards)"],
                  [(row["epoch"], row["train"].get("context_present"), row["train"].get("context_absent"))
                   for row in rows])

    def plot(title, key, section=None):
        series = {name: [(record.get(section, {}) if section else record).get(key)
                         for record in records] for name, records in groups.items()}
        history_plot(last, title, series, percentage=key != "loss")

    plot("Binary cross-entropy" if comparison else "Content cross-entropy", "loss")
    if comparison:
        print("Comparison training records BCE and sampling counts. Accuracy and recall are validation metrics.")
    plot("Accuracy", "accuracy")
    if comparison:
        for key in ("balanced_accuracy", "positive_recall", "negative_recall"):
            plot(key.replace("_", " ").title(), key)
        table(["Epoch", "Mode", "Category", "Pairs", "Accuracy", "BCE"],
              [(row["epoch"], mode, category, values.get("pairs"), values.get("accuracy"), values.get("loss"))
               for mode, records in groups.items() if mode != "train"
               for row, record in zip(rows, records, strict=True)
               for category, values in record.get("categories", {}).items()])
    else:
        for key in ("accuracy", "precision", "recall", "f1"):
            plot(f"Macro {key}", key, "macro")
    history_plot(last, "Learning rate", {"train": [row.get("learning_rate") for row in rows]},
                 learning_rate=True)


def _image(board, index):
    rgb = (board.images[index].permute(1, 2, 0) * 255).byte().cpu().numpy()
    return Image.fromarray(rgb).resize((80, 80), Image.Resampling.NEAREST)


def _examples(board, indices, label):
    print(f"{board.metadata.sample_id} {label}")
    strip = Image.new("RGB", (80 * len(indices), 80))
    for column, index in enumerate(indices):
        strip.paste(_image(board, index), (80 * column, 0))
    display(strip)


def _source_board(root, board, cells):
    metadata = board.metadata
    source = BoardDataset(root, metadata.split)
    image = Image.fromarray(source[source.sample_ids.index(metadata.sample_id)].image)
    draw = ImageDraw.Draw(image)
    for cell, color in zip(cells, ("orange", "cyan"), strict=True):
        row, column = divmod(cell, board.columns)
        draw.rectangle((metadata.x_edges[column], metadata.y_edges[row],
                        metadata.x_edges[column + 1], metadata.y_edges[row + 1]),
                       outline=color, width=2)
    image.thumbnail((640, 480))
    display(image)


def _sample(config, root, split, limit, seed, device="cpu"):
    source = BoardDataset(root, split)
    comparison = isinstance(config, dedicated.COMPARISON)
    loader = make_comparison_loader if comparison else make_content_loader
    dataset = loader(source, config).dataset
    rng = Random(seed)
    for index in rng.sample(range(len(source)), min(limit, len(source))):
        sample = dataset[index]
        if comparison and sample.native is not None:
            sample = replace(sample, board=sample.prepare(device), native=None)
        elif isinstance(sample, NativeBoardSample):
            sample = single_board_cells(collate_native_boards([sample]), device)
        if not comparison:
            sample = replace(sample, content=board_content(sample.metadata))
        yield sample


def verify(config, *, dataset_root=None, limit=8, seed=42):
    """Inspect split inventories and a bounded sample of training boards."""
    root = dataset_root or config.dataset_root
    sources = [BoardDataset(root, split) for split in ("train", "val", "test")]
    manifest = sources[0].manifest
    print("Split inventory", root, manifest["dataset_name"], manifest["config_sha256"],
          {source.split: len(source) for source in sources})
    print(f"Representative inspection only · adaptive {config.extraction_method} · "
          f"{config.extraction_implementation} · sampled train boards (up to {limit}, seed {seed})")
    comparison = isinstance(config, dedicated.COMPARISON)
    stats = SamplingDiagnostics()
    sizes, content, states = Counter(), Counter(), Counter()
    excluded = shown = 0
    for sample in _sample(config, root, "train", limit, seed):
        board = sample.board if comparison else sample
        sizes[tuple(board.images.shape[-2:])] += 1
        if comparison:
            stats.update(sample)
            for i in range(min(2, len(sample.targets), 8 - shown)):
                category = PairCategory(sample.categories[i].item()).name
                _examples(board, sample.pair_indices[i].tolist(), f"{category} equal={bool(sample.targets[i])}")
                shown += 1
        else:
            valid = board.extraction_valid
            excluded += int((~valid).sum())
            content.update(board.content[valid].tolist())
            states.update(board.visible[valid].tolist())
            for index in valid.nonzero().flatten().tolist()[:min(2, 8 - shown)]:
                _examples(board, [index], DEDICATED_CLASSES[board.content[index]])
                shown += 1
    print("Sampled board cell sizes", dict(sizes))
    if comparison:
        print("Sampled pairs", _sampling(stats))
    else:
        print("Sampled valid content", {name: content[i] for i, name in enumerate(DEDICATED_CLASSES)})
        print("Hidden", states[VISIBLE_CLASSES.index("hidden")],
              "Revealed empty", states[VISIBLE_CLASSES.index("revealed_empty")], "Excluded", excluded)


def _report(family, result):
    if family == "comparison":
        print("Full split sampling", result["sampling"])
        modes = {"Primary": result["primary"]}
        if result["context_free"] is not None:
            modes = {"Context enabled": result["primary"], "Context free": result["context_free"]}
        table(["Metric", *modes], [(key, *(m[key] for m in modes.values()))
                                   for key in result["primary"] if key != "categories"])
        table(["Category", "Pairs", "Fraction", *[f"{mode} {metric}" for mode in modes
                                                  for metric in ("accuracy", "BCE")]],
              [(name, values["pairs"], values["fraction"],
                *(m["categories"][name][key] for m in modes.values() for key in ("accuracy", "loss")))
               for name, values in result["primary"]["categories"].items()])
    else:
        print("Content loss", result["loss"], "Accuracy", result["accuracy"],
              "Cells", result["cells"], "Excluded", result["excluded"], "Macro", result["macro"])
        table(["Content", "Support", "Precision", "Recall", "F1"],
              [(name, row["support"], row["precision"], row["recall"], row["f1"])
               for name, row in result["classes"].items()])
        table(["Expected / predicted", *DEDICATED_CLASSES],
              [(name, *counts) for name, counts in zip(DEDICATED_CLASSES, result["confusion_matrix"], strict=True)])
        table(["Source state", "Support", "Correct content", "Content accuracy"],
              [(key, row["support"], row["correct"], row["accuracy"])
               for key, row in result["canonical"].items()
               if key in ("hidden", "revealed_empty", "revealed_digits", "special_states")])


@torch.no_grad()
def evaluate(family, run_dir, split="test", checkpoint="best", device="auto", *, dataset_root=None,
             limit=8, seed=42):
    result = dedicated.evaluate(family, run_dir, split, checkpoint, device, dataset_root=dataset_root, progress=True)
    comparison = family == "comparison"
    load = comparison_runs.load_comparison_model if comparison else content_runs.load_content_model
    model, config = load(run_dir, checkpoint, device)
    print("Full split metrics", config.architecture, checkpoint, split)
    _report(family, result)
    print(f"Examples from up to {limit} sampled boards (seed {seed})")
    conditioned = config.architecture == dedicated.MODEL_C
    remaining = {True: 4, False: 4}
    root = dataset_root or config.dataset_root
    target_device = next(model.parameters()).device
    for sample in _sample(config, root, split, limit, seed, target_device):
        if not any(remaining.values()):
            break
        board = sample.board if comparison else sample
        if comparison:
            if not len(sample.targets):
                continue
            if conditioned:
                logits, fallback = _forward(model, sample, target_device, True, both=True)
                free = fallback.sigmoid().cpu()
            else:
                logits = _forward(model, sample, target_device, False)
                free = None
            scores = logits.sigmoid().cpu()
            correct = (scores >= config.threshold) == sample.targets
            indices = range(len(scores))
        else:
            indices = board.extraction_valid.nonzero().flatten()
            if not len(indices):
                continue
            scores, predictions = model(board.images.to(target_device)[indices.to(target_device)]).softmax(1).cpu().max(1)
            correct = predictions == board.content[indices]
        for i in Random(seed).sample(range(len(indices)), len(indices)):
            if not any(remaining.values()):
                break
            ok = bool(correct[i])
            if not remaining[ok]:
                continue
            remaining[ok] -= 1
            label = "Correct" if ok else "Incorrect"
            if comparison:
                cells = sample.pair_indices[i].tolist()
                locations = [divmod(cell, board.columns) for cell in cells]
                category = PairCategory(sample.categories[i].item()).name
                label += f" {locations} {category} equal={bool(sample.targets[i])} P(equal)={scores[i]:.3f}"
                if conditioned:
                    label += f" context-free={free[i]:.3f}"
                _examples(board, cells, label)
                if conditioned and not ok:
                    _source_board(root, board, cells)
            else:
                cell = indices[i].item()
                label += f" {VISIBLE_CLASSES[board.visible[cell]]} expected={DEDICATED_CLASSES[board.content[cell]]}"
                label += f" predicted={DEDICATED_CLASSES[predictions[i]]} confidence={scores[i]:.1%}"
                _examples(board, [cell], label)
    print("Examples shown", {key: 4 - count for key, count in remaining.items()})
    return result
