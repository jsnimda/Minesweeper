"""Select and visualize representative revision-10 observations."""
import random

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
import numpy as np

from grid_geometry.dataset.loader import PhaseDataset


OBJECTIVES = ("boundary", "interior", "negative", "hard_negative")


def select_representative_samples(records, seed=42):
    """Select diagnostic observations from metadata without loading images."""
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    result = {}
    for objective in OBJECTIVES:
        candidates = [record for record in ordered if record.get("objective") == objective]
        selected = {}
        unavailable = []

        def choose(label, predicate):
            record = next((item for item in candidates if predicate(item)), None)
            if record is None:
                unavailable.append(label)
                return
            key = (record["split"], record["sample_id"])
            selected.setdefault(key, {
                "record": record,
                "reasons": [],
            })["reasons"].append(label)

        choose("representative", lambda item: True)
        if objective == "boundary":
            for side in ("left", "right", "top", "bottom"):
                choose(f"{side} anchor", lambda item, side=side: item["preprocessing"].get("anchor_side") == side)
        if objective == "interior":
            choose("no supervised boundary", lambda item: not any(item["preprocessing"].get("visible_sides", {}).values()))
            choose("supervised boundaries visible", lambda item: any(item["preprocessing"].get("visible_sides", {}).values()))
            choose("all supervised boundaries visible", lambda item: all(
                item["preprocessing"].get("visible_sides", {}).get(side, False)
                for side in ("left", "right", "top", "bottom")
            ))
        positives = [item for item in candidates if item.get("effective_pitch_x") is not None]
        if positives:
            for label, item in (("small effective pitch", min(positives, key=lambda item: item["effective_pitch_x"])),
                                ("large effective pitch", max(positives, key=lambda item: item["effective_pitch_x"]))):
                choose(label, lambda record, item=item: record is item)
        choose("upscaling", lambda item: item["preprocessing"]["actual_scale"][0] > 1.0)
        choose("downscaling", lambda item: item["preprocessing"]["actual_scale"][0] < 1.0)
        def has_padding(item):
            left, top, right, bottom = item["preprocessing"]["source_crop"]
            width, height = item["source"]["captured_size"]
            return left < 0 or top < 0 or right > width or bottom > height

        choose("padding", has_padding)
        result[objective] = {
            "samples": list(selected.values()),
            "unavailable": unavailable,
        }
    return result


def observation_metadata(record):
    """Format saved intent, geometry and capture information for a diagnostic."""
    source = record.get("source") or {}
    native = source.get("native_board") or {}
    requested = source.get("requested_game") or {}
    preprocessing = record.get("preprocessing") or {}
    intent = record.get("observation_intent") or {}
    cell_size = requested.get("appearance", {}).get("cell_size", native.get("requested_cell_size"))
    def formatted(value):
        if isinstance(value, (tuple, list)):
            return "(" + ", ".join(formatted(item) for item in value) + ")"
        return f"{value:.2f}" if isinstance(value, float) else str(value)

    pieces = [
        f"{record['split']}/{record['sample_id']}",
        f"objective={record.get('objective')}",
        f"source={source.get('scene_mode')}",
        f"scale={formatted(preprocessing.get('actual_scale'))}",
        f"interpolation={preprocessing.get('interpolation')}",
        f"known={record.get('known_pixel_fraction', 0):.1%}",
    ]
    if record.get("geometry") is not None:
        pieces.extend((
            f"native cell={cell_size}",
            f"desired pitch={formatted(intent.get('desired_pitch'))}",
            f"actual pitch={formatted((record.get('effective_pitch_x'), record.get('effective_pitch_y')))}",
            f"visible periods={formatted(preprocessing.get('visible_periods'))}",
            f"anchor={preprocessing.get('anchor_side')}",
        ))
    else:
        app = source.get("designated_application") or {}
        pieces.extend((
            f"application={app.get('type')}",
            f"reference cell={intent.get('reference_cell_size')}",
            f"reference pitch={formatted(intent.get('reference_pitch'))}",
        ))
    return " | ".join(pieces)


def visualize_samples(records, destination):
    """Render selected metadata entries, generating targets only for those entries."""
    datasets = {}
    for item in records:
        record = item["record"]
        split = record["split"]
        if split not in datasets:
            datasets[split] = PhaseDataset(destination, split)
        dataset = datasets[split]
        sample = dataset.load_sample(dataset.names.index(record["sample_id"]))
        geometry = record.get("geometry")
        if geometry is None:
            fig, axis = plt.subplots(figsize=(7, 7), constrained_layout=True)
            axes = [axis]
        else:
            fig, grid = plt.subplots(2, 4, figsize=(16, 9), constrained_layout=True)
            axes = list(grid.ravel())
        axis = axes[0]
        width, height = dataset.size
        axis.imshow(sample.image.permute(1, 2, 0), extent=(0, width, height, 0))
        left, top, right, bottom = record["known_box"]
        axis.add_patch(Rectangle((left, top), right - left, bottom - top, fill=False,
                                 edgecolor="lime", linewidth=1.5, linestyle=":"))
        legend = [Line2D([0], [0], color="lime", linestyle=":", label="known region")]
        if geometry is not None:
            ox, oy = geometry["origin_x"], geometry["origin_y"]
            px, py = geometry["pitch_x"], geometry["pitch_y"]
            vl, vt, vr, vb = geometry["visible_box"]
            rows, columns = record["board_dimensions"]
            for x in ox + np.arange(columns + 1) * px:
                axis.plot((x, x), (vt, vb), color="yellow", linewidth=0.5)
            for y in oy + np.arange(rows + 1) * py:
                axis.plot((vl, vr), (y, y), color="yellow", linewidth=0.5)
            axis.add_patch(Rectangle((vl, vt), vr - vl, vb - vt, fill=False,
                                     edgecolor="cyan", linewidth=1.5, linestyle="--"))
            legend.extend((
                Line2D([0], [0], color="yellow", linewidth=0.5, label="lattice"),
                Line2D([0], [0], color="cyan", linestyle="--", label="physical board"),
            ))
            anchor = record["preprocessing"].get("anchor_side")
            if anchor:
                coordinates = {
                    "left": ((vl, vl), (vt, vb)),
                    "right": ((vr, vr), (vt, vb)),
                    "top": ((vl, vr), (vt, vt)),
                    "bottom": ((vl, vr), (vb, vb)),
                }
                axis.plot(*coordinates[anchor], color="magenta", linewidth=2)
                legend.append(Line2D([0], [0], color="magenta", label="anchor boundary"))
            targets = sample.targets.numpy()
            for index, title in ((4, "Occupancy"), (5, "Left boundary"), (6, "Right boundary"),
                                 (7, "Top boundary"), (8, "Bottom boundary")):
                axes[index - 3].imshow(targets[index], cmap="gray", vmin=0, vmax=1)
                axes[index - 3].set_title(title)
            axes[6].imshow(sample.phase_mask.numpy(), cmap="gray", vmin=0, vmax=1)
            axes[6].set_title("Phase supervision")
            axes[7].imshow(sample.occupancy_mask.numpy(), cmap="gray", vmin=0, vmax=1)
            axes[7].set_title("Known supervision")
        axis.set_xlim(0, width)
        axis.set_ylim(height, 0)
        axis.set_title(", ".join(item["reasons"]))
        axis.legend(handles=legend, loc="lower right", fontsize=7)
        for panel in axes:
            panel.axis("off")
        fig.suptitle(observation_metadata(record), fontsize=9, wrap=True)
        plt.show()
