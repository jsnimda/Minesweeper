"""Live batch metrics for dedicated training and evaluation."""

from contextlib import contextmanager
from time import perf_counter

from . import training


def resolution(images):
    return f"{images.shape[-2]}×{images.shape[-1]}"


@contextmanager
def batches(loader, description, unit):
    if description is None:
        yield None
        return

    with training.tqdm(total=training._batch_total(loader), desc=description, unit="batch") as bar:
        started = perf_counter()

        def update(size, count, loss, correct, context_free=None):
            elapsed = perf_counter() - started
            values = dict(
                objective=f"{loss / count:.4f}" if count else "n/a",
                accuracy=f"{correct / count:.2%}" if count else "n/a",
                resolution=size,
            )
            values[f"{unit}_per_s"] = f"{count / elapsed:.1f}" if elapsed > 0 else "n/a"
            if context_free is not None:
                values["context_free_objective"] = f"{context_free.loss / count:.4f}" if count else "n/a"
                free_correct = context_free.confusion[0] + context_free.confusion[3]
                values["context_free_accuracy"] = f"{free_correct / count:.2%}" if count else "n/a"
            bar.set_postfix(**values, refresh=False)
            bar.update(1)

        yield update
