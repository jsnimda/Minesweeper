"""Notebook-oriented prediction and history visualizations."""
import math

import numpy as np
import torch

from ..models.unet import phase_predictions
from .reporting import realized_crop_category


def plot_sample(model, sample, device='cpu'):
    """Replay model channels only; overlay saved decisions separately."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    model.eval()
    with torch.inference_mode():
        pred = phase_predictions(model(sample.image[None].to(device)))[0].cpu().numpy()
    target = sample.targets.numpy(); mask = sample.phase_mask.numpy()
    known = sample.occupancy_mask.numpy()
    fig, axes = plt.subplots(5, 4, figsize=(16, 18))
    axes[0, 0].imshow(sample.image.permute(1,2,0)); axes[0,0].set_title('Image and geometry')
    g = sample.metadata.get('geometry')
    if g:
        l,t,r,b = g['visible_box']; axes[0,0].add_patch(Rectangle((l,t),r-l,b-t, fill=False, edgecolor='lime', label='physical board' if sample.metadata.get('complete') else 'visible board extent (may be censored)'))
    box = sample.metadata.get('known_box')
    if box:
        x0, y0, x1, y1 = box
        axes[0, 0].add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fill=False, edgecolor='yellow', linestyle='--', label='known region'))
    axes[0,0].set_xlim(0, sample.image.shape[2]); axes[0,0].set_ylim(sample.image.shape[1], 0)
    if g or box: axes[0,0].legend()
    panels = [(np.ma.masked_where(~mask, target[0]), 'GT x cosine', -1, 1, 'coolwarm'),
              (np.ma.masked_where(~known, pred[0]), 'Pred x cosine (known)', -1, 1, 'coolwarm'),
              (np.ma.masked_where(~mask, target[2]), 'GT y cosine', -1, 1, 'coolwarm'),
              (np.ma.masked_where(~known, pred[2]), 'Pred y cosine (known)', -1, 1, 'coolwarm'),
              (np.ma.masked_where(~known, target[4]), 'GT occupancy', 0, 1, 'gray'),
              (np.ma.masked_where(~known, pred[4]), 'Pred occupancy', 0, 1, 'gray'),
              (mask, 'Phase mask', 0, 1, 'gray'),
              (sample.occupancy_mask.numpy(), 'Occupancy mask', 0, 1, 'gray')]
    for ax, (data, title, vmin, vmax, cmap) in zip(axes.flat[1:9], panels):
        view = ax.imshow(data, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(title)
        fig.colorbar(view, ax=ax, fraction=.046, pad=.04)
    for axis, start in enumerate((0, 2)):
        error = np.abs(np.arctan2(pred[start+1]*target[start]-pred[start]*target[start+1], pred[start]*target[start]+pred[start+1]*target[start+1]))
        valid = mask & (np.hypot(pred[start], pred[start+1]) > 1e-8)
        view = axes.flat[9+axis].imshow(np.ma.masked_where(~valid, error), vmin=0, vmax=np.pi, cmap='magma')
        axes.flat[9+axis].set_title(('x' if axis == 0 else 'y') + ' absolute phase error (rad)')
        fig.colorbar(view, ax=axes.flat[9+axis], fraction=.046, pad=.04)
    axes.flat[11].axis('off')
    axes.flat[11].text(
        0, 1,
        f"{sample.metadata['sample_id']}\n"
        f"sampling objective: {sample.metadata.get('objective') or 'unavailable'}\n"
        f"realized crop category: {realized_crop_category(sample.metadata) or 'unavailable'}\n"
        "Saved recognition decisions shown separately",
        va='top', wrap=True,
    )
    for row, (label, maps) in enumerate((("Ground truth", target), ("Prediction", pred))):
        for index, side in enumerate(("left", "right", "top", "bottom")):
            ax = axes[3 + row, index]
            view = ax.imshow(np.ma.masked_where(~known, maps[5 + index]), vmin=0, vmax=1, cmap="gray")
            ax.set_title(f"{label}: {side} boundary")
            fig.colorbar(view, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout(); return fig


def overlay_saved_global(ax, global_record):
    """Overlay saved sample-coordinate joint geometry without rerunning decoding."""
    from matplotlib.patches import Rectangle

    joint = global_record.get("joint_boundary") or {}
    candidate = joint.get("candidate") or {}
    edges = candidate.get("edges")
    if edges is not None and len(edges) == 4:
        left, top, right, bottom = edges
        ax.add_patch(Rectangle(
            (left, top),
            right - left,
            bottom - top,
            fill=False,
            edgecolor="magenta",
            linestyle="--",
            linewidth=1.5,
            label="saved candidate lattice",
        ))
    else:
        return
    labels = set()
    for name in ("left", "right", "top", "bottom"):
        side = (joint.get("sides") or {}).get(name) or {}
        position = side.get("physical_position")
        if position is None:
            continue
        confirmed = side.get("confirmed") is True
        label = "saved confirmed physical side" if confirmed else "saved unconfirmed physical side"
        kwargs = {
            "color": "deepskyblue" if confirmed else "orange",
            "linestyle": "-" if confirmed else ":",
            "linewidth": 2,
            "label": label if label not in labels else "_nolegend_",
        }
        if name in ("left", "right"):
            ax.plot((position, position), (top, bottom), **kwargs)
        else:
            ax.plot((left, right), (position, position), **kwargs)
        labels.add(label)
    ax.legend(fontsize="small")


def overlay_saved_local_boundaries(ax, sides):
    """Mark saved physical peaks and snapped coordinates in sample space."""
    labels = set()
    for side, value in sides.items():
        draw = ax.axvline if side in ("left", "right") else ax.axhline
        for key, color, style, label in (
            ("position", "deepskyblue", "-", "saved physical peak"),
            ("snapped_coordinate", "magenta", "--", "saved snapped edge"),
        ):
            coordinate = value.get(key)
            if coordinate is not None:
                draw(coordinate, color=color, linestyle=style, linewidth=1.5,
                     label=label if label not in labels else "_nolegend_")
                labels.add(label)
    if labels:
        ax.legend(fontsize="small")


def overlay_saved_local_lattice(ax, lattice, known_box):
    """Show the saved periodic lattice in known pixels, without implying an extent."""
    if lattice is None or known_box is None:
        return
    left, top, right, bottom = known_box
    for axis, low, high, along_low, along_high in (
        ("x", left, right, top, bottom),
        ("y", top, bottom, left, right),
    ):
        origin, pitch = lattice[f"origin_{axis}"], lattice[f"pitch_{axis}"]
        if not math.isfinite(origin) or not math.isfinite(pitch) or pitch <= 0:
            raise ValueError("invalid saved local lattice")
        indices = np.arange(math.ceil((low - origin) / pitch), math.floor((high - origin) / pitch) + 1)
        coordinates = origin + indices * pitch
        draw = ax.vlines if axis == "x" else ax.hlines
        draw(coordinates, along_low, along_high, colors="white", linestyles=":",
             linewidth=.65, alpha=.65,
             label="saved periodic lattice (known region)" if axis == "x" else "_nolegend_")
    ax.legend(fontsize="small")


def overlay_saved_equivalent_boundaries(ax, record):
    """Display historical equivalent extents and targets from the saved record."""
    sides = (record.get("equivalent_boundaries") or {}).get("sides", {})
    if not sides:
        return
    labels = set()
    for side in ("left", "top", "right", "bottom"):
        values = sides.get(side, {})
        draw = ax.axvline if side in ("left", "right") else ax.axhline
        for coordinate in values.get("targets", ()):
            label = "saved equivalent target"
            draw(coordinate, color="cyan", linestyle=":", linewidth=1,
                 label=label if label not in labels else "_nolegend_")
            labels.add(label)
        coordinate = values.get("predicted")
        if coordinate is not None:
            label = "saved equivalent extent"
            draw(coordinate, color="red", linestyle="--", linewidth=1,
                 label=label if label not in labels else "_nolegend_")
            labels.add(label)
    if labels:
        ax.legend(fontsize="small")
