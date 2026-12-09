"""Saved full-screenshot diagnostics; no model or device initialization."""
from pathlib import Path
import random

import numpy as np
from PIL import Image


def global_failure_groups(records):
    predicates = {
        "missing candidate": lambda r: r["candidate"] is None,
        "incorrect candidate rejected": lambda r: r["candidate"] is not None and not r["correct"] and not r["accepted"],
        "incorrect candidate accepted": lambda r: not r["correct"] and r["accepted"],
        "correct candidate rejected": lambda r: r["correct"] and not r["accepted"],
    }
    return {
        label: sorted((r for r in records if predicate(r)), key=lambda r: r["sample_id"])
        for label, predicate in predicates.items()
    }


def select_global_examples(records, *, seed, failure_limit=2):
    """One representative per size category, plus bounded failure examples."""
    if type(failure_limit) is not int or failure_limit < 0:
        raise ValueError("failure_limit must be a nonnegative integer")
    shuffled = sorted(records, key=lambda r: r["sample_id"])
    random.Random(seed).shuffle(shuffled)
    selected = {}
    for category in sorted({r["category"] for r in records}):
        record = next(r for r in shuffled if r["category"] == category)
        selected.setdefault(record["sample_id"], []).append(category)
    for label, group in global_failure_groups(records).items():
        for record in group[:failure_limit]:
            selected.setdefault(record["sample_id"], []).append(label)
    return selected


def plot_global_record(dataset_root, record):
    """Use saved screenshot-coordinate boxes and unique observation indices."""
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.patches import Rectangle

    with Image.open(Path(dataset_root) / "global" / record["image"]) as source:
        image = source.convert("RGB")
    width, height = image.size
    fig, (geometry_ax, search_ax) = plt.subplots(1, 2, figsize=(15, 7))
    for ax in (geometry_ax, search_ax):
        ax.imshow(image, extent=(0, width, height, 0))
        ax.set_xlim(0, width)
        ax.set_ylim(height, 0)
        ax.set_axis_off()

    def rectangle(ax, box, color, label, style="-", linewidth=1.8):
        if box is None:
            return
        left, top, right, bottom = box
        ax.add_patch(Rectangle((left, top), right - left, bottom - top,
                               fill=False, edgecolor=color, linewidth=linewidth,
                               linestyle=style, label=label))

    target = record["target_geometry"]["visible_box"]
    for ax in (geometry_ax, search_ax):
        rectangle(ax, target, "lime", "Ground truth")
        rectangle(ax, record["detection_box"], "orange", "Perturbed detection", "--")
    candidate = record["candidate"]
    if candidate is not None:
        rectangle(geometry_ax, candidate["physical_box"], "deepskyblue", "Candidate physical")
        rectangle(geometry_ax, candidate["lattice_box"], "magenta", "Candidate lattice", "--")
        left, top, right, bottom = candidate["lattice_box"]
        segments = [((x, top), (x, bottom)) for x in np.linspace(left, right, candidate["columns"] + 1)]
        segments += [((left, y), (right, y)) for y in np.linspace(top, bottom, candidate["rows"] + 1)]
        geometry_ax.add_collection(LineCollection(segments, colors="magenta", linewidths=.5, alpha=.6))
    else:
        for side, values in record["boundaries"].items():
            position = values["position"]
            if position is not None:
                draw = geometry_ax.axvline if side in ("left", "right") else geometry_ax.axhline
                draw(position, color="deepskyblue", linestyle=":", label=f"Resolved {side}")
    search = record["search"]
    observations = search["observations"]
    initial = set(search["initial_indices"])
    coverage_start = len(observations) - search["coverage_observations"]
    labels = set()
    for index, observation in enumerate(observations):
        label, color = (("Initial tile", "white") if index in initial else
                        ("Coverage tile", "yellow") if index >= coverage_start else
                        ("Retry tile", "deepskyblue"))
        box = observation["known_source_box"]
        if box is None:
            continue
        rectangle(search_ax, box, color, label if label not in labels else "_nolegend_", ":", 1.2)
        labels.add(label)
        search_ax.text(box[0], box[1], str(index), color=color, fontsize=7,
                       bbox={"facecolor": "black", "alpha": .6, "pad": 1, "edgecolor": "none"})
    geometry_ax.set_title(f"{record['status']}; correct={record['correct']}; accepted={record['accepted']}")
    search_ax.set_title(f"Known tile extents; scale={search['selected_scale']}; calls={record['model_calls']['total']}")
    for ax in (geometry_ax, search_ax):
        ax.legend(loc="upper center", bbox_to_anchor=(.5, -.02), fontsize="small", ncol=2)
    fig.suptitle(f"{record['sample_id']} — {record['category']}")
    fig.tight_layout()
    return fig
