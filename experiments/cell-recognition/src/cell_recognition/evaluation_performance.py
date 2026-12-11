"""Single-pass evaluation timing (host wall-clock, not GPU kernel timing)."""

from collections import defaultdict
from statistics import mean, median
from time import perf_counter

import numpy as np

SCHEMA_VERSION = 1
SEMANTICS = (
    "Host wall-clock intervals from perf_counter without accelerator synchronization; "
    "a stage may wait for previously submitted work. Loader wait is exposed retrieval "
    "time (including iterator startup), not total worker CPU time. Batch durations "
    "include loader wait, preparation, forward, loss/metrics and prediction collection. "
    "Split duration covers evaluate_epoch, including final metric aggregation, but "
    "excludes dataset validation, checkpoint loading, loader construction and artifact writes. "
    "No dedicated warmup or repeated inference; recorded timings describe the original evaluation."
)
STAGES = ("loader_wait", "preparation", "model_forward", "loss_and_checks", "decoding_and_transfer",
          "metrics", "prediction_collection", "other")


def _summary(rows):
    seconds = sum(row["seconds"] for row in rows)
    cells = sum(row["cells"] for row in rows)
    latencies = [row["seconds"] for row in rows]
    return {
        "batches": len(rows), "boards": sum(row["boards"] for row in rows), "cells": cells,
        "seconds": seconds, "cells_per_second": cells / seconds if seconds else None,
        "mean_batch_seconds": mean(latencies), "median_batch_seconds": median(latencies),
        "p90_batch_seconds": float(np.percentile(latencies, 90)),
        "durations": {stage: sum(row["durations"][stage] for row in rows) for stage in STAGES},
    }


class EvaluationTimings:
    """Optional recorder for the existing evaluation loop; never invokes the model."""

    def __init__(self):
        self.started = perf_counter()
        self.rows = []

    def start_loading(self):
        self.batch_started = self.last = perf_counter()
        self.durations = dict.fromkeys(STAGES, 0.0)

    def mark(self, stage):
        now = perf_counter()
        self.durations[stage] += now - self.last
        self.last = now

    def end_batch(self, batch):
        self.mark("other")
        self.rows.append({
            "batch": len(self.rows) + 1,
            "input_height": int(batch.images.shape[-2]), "input_width": int(batch.images.shape[-1]),
            "boards": batch.num_boards, "cells": batch.num_cells,
            "seconds": self.last - self.batch_started, "durations": self.durations,
        })
        self.start_loading()

    def report(self):
        seconds = perf_counter() - self.started
        total = _summary(self.rows)
        groups = defaultdict(list)
        for row in self.rows:
            groups[(row["input_height"], row["input_width"])].append(row)
        return {
            "schema_version": SCHEMA_VERSION, "semantics": SEMANTICS,
            "seconds": seconds, "cells_per_second": total["cells"] / seconds if seconds else None,
            "outside_batches_seconds": max(0.0, seconds - total["seconds"]),
            "total": total,
            "by_resolution": {f"{h}x{w}": _summary(rows) for (h, w), rows in sorted(groups.items())},
            "batch_records": self.rows,
        }
