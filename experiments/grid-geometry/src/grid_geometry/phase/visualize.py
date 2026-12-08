"""Notebook-oriented prediction and history visualizations."""
import numpy as np
import torch

from .models.unet import phase_predictions
from .evaluate import boundary_record, local_recognition


def plot_history(history):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    for split in ("train", "validation"):
        epochs = [row["epoch"] for row in history]
        for axis, metric in zip(axes, ("loss", "boundary_loss")):
            values = [row[split]["metrics"]["all"][metric] for row in history]
            axis.plot(epochs, values, marker="o", markersize=3, label=split)
    for axis, title in zip(axes, ("Total loss", "Boundary loss")):
        axis.set(xlabel="Epoch", ylabel=title)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        axis.legend()
    return fig


def plot_sample(model, sample, device='cpu'):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    model.eval()
    with torch.inference_mode():
        pred = phase_predictions(model(sample.image[None].to(device)))[0].cpu().numpy()
    target = sample.targets.numpy(); mask = sample.phase_mask.numpy()
    decoded, validation = local_recognition(sample.metadata, pred)
    fig, axes = plt.subplots(4, 4, figsize=(16, 15))
    axes[0, 0].imshow(sample.image.permute(1,2,0)); axes[0,0].set_title('Image and geometry')
    g = sample.metadata.get('geometry')
    if g:
        l,t,r,b = g['visible_box']; axes[0,0].add_patch(Rectangle((l,t),r-l,b-t, fill=False, edgecolor='lime', label='ground truth'))
        sides = boundary_record(sample.metadata, decoded.hypotheses[0] if decoded.hypotheses else None)['sides']
        for name, side in sides.items():
            for coordinate in side['targets']:
                draw = axes[0, 0].axvline if name in ('left', 'right') else axes[0, 0].axhline
                draw(coordinate, color='cyan', linestyle=':', linewidth=1, label='GT equivalent lines' if name == 'left' and coordinate == side['targets'][0] else None)
    if decoded.hypotheses:
        h=decoded.hypotheses[0]; axes[0,0].add_patch(Rectangle((h.x.origin,h.y.origin),h.x.end-h.x.origin,h.y.end-h.y.origin,fill=False,edgecolor='red',label='decoded equivalent extent'))
    axes[0,0].set_xlim(0, sample.image.shape[2]); axes[0,0].set_ylim(sample.image.shape[1], 0)
    if g or decoded.hypotheses: axes[0,0].legend()
    panels = [(target[0], 'GT x cosine', -1, 1, 'coolwarm'),
              (pred[0], 'Pred x cosine', -1, 1, 'coolwarm'),
              (target[2], 'GT y cosine', -1, 1, 'coolwarm'),
              (pred[2], 'Pred y cosine', -1, 1, 'coolwarm'),
              (target[4], 'GT occupancy', 0, 1, 'gray'),
              (pred[4], 'Pred occupancy', 0, 1, 'gray'),
              (mask, 'Phase mask', 0, 1, 'gray'),
              (sample.occupancy_mask.numpy(), 'Occupancy mask', 0, 1, 'gray')]
    for ax, (data, title, vmin, vmax, cmap) in zip(axes.flat[1:9], panels):
        view = ax.imshow(data, vmin=vmin, vmax=vmax, cmap=cmap)
        ax.set_title(f'{title}\nrange: {np.min(data):.3f}–{np.max(data):.3f}')
        fig.colorbar(view, ax=ax, fraction=.046, pad=.04)
    for axis, start in enumerate((0, 2)):
        error = np.abs(np.arctan2(pred[start+1]*target[start]-pred[start]*target[start+1], pred[start]*target[start]+pred[start+1]*target[start+1]))
        valid = mask & (np.hypot(pred[start], pred[start+1]) > 1e-8)
        view = axes.flat[9+axis].imshow(np.ma.masked_where(~valid, error), vmin=0, vmax=np.pi, cmap='magma')
        axes.flat[9+axis].set_title(('x' if axis == 0 else 'y') + ' absolute phase error (rad)')
        fig.colorbar(view, ax=axes.flat[9+axis], fraction=.046, pad=.04)
    axes.flat[11].axis('off'); axes.flat[11].text(0,1,f"{sample.metadata['sample_id']}\ncategory: {sample.metadata.get('category')}\ndecoder: {decoded.status}\nvalidation: {validation.reasons if validation else 'no hypothesis'}",va='top',wrap=True)
    for index, side in enumerate(("left", "right", "top", "bottom")):
        ax = axes.flat[12 + index]
        view = ax.imshow(pred[5 + index], vmin=0, vmax=1, cmap="gray")
        ax.set_title(f"Predicted {side} boundary")
        fig.colorbar(view, ax=ax, fraction=.046, pad=.04)
    fig.tight_layout(); return fig
