"""Notebook training history visualization."""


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
