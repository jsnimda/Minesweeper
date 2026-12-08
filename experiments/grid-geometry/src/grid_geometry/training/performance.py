"""Supplementary host wall-clock performance records, schema version 1.

Intervals use perf_counter without accelerator synchronization. Operation timings
may wait for previously submitted accelerator work. Retrieval is exposed loader
wait, not total worker CPU time. Invocation snapshots end immediately before the
sidecar write; the final sidecar replacement itself is excluded. Earlier sidecar
writes are included in invocation overhead, not in complete epoch durations.
Complete epoch timing ends immediately after the history and summary writes,
before the performance snapshot and epoch report.
Checkpoints and history remain authoritative when this optional file is absent.

The top-level object contains schema_version, semantics, invocations and epochs.
Invocation records hold scope, device/AMP settings, status, epoch range, seconds
and exclusive breakdown. Epoch records hold split durations and counts, both
epoch intervals, and separate checkpoint and artifact write intervals. A null
split means operation details were not recorded; a null best write means that
epoch did not save a new best. Epoch numbers refer to authoritative history.
"""
import json
import math
import time
import warnings
from pathlib import Path

SCHEMA_VERSION = 1
SEMANTICS = (
    "Host wall-clock intervals from perf_counter; accelerator work can be "
    "asynchronous and intervals can include earlier work. Retrieval measures "
    "exposed loader wait. Invocation cutoff precedes its final performance.json "
    "write; earlier performance writes are included in other overhead."
)


class Timings:
    """Accumulate non-overlapping intervals and counts for one split."""

    def __init__(self):
        self.durations = {}
        self.counts = {}

    def add(self, name, started, count=1):
        self.durations[name] = self.durations.get(name, 0.0) + time.perf_counter() - started
        self.counts[name] = self.counts.get(name, 0) + count

    def record(self, seconds):
        return {
            "seconds": seconds,
            "durations": dict(self.durations, other=max(0.0, seconds - sum(self.durations.values()))),
            "counts": self.counts,
        }


def empty_performance():
    return {"schema_version": SCHEMA_VERSION, "semantics": SEMANTICS, "invocations": [], "epochs": []}


def load_performance(directory, completed_epoch=None):
    """Load optional records and discard records beyond the last checkpoint."""
    path = Path(directory) / "performance.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text())
        if data.get("schema_version") != SCHEMA_VERSION or not isinstance(data.get("epochs"), list) or not isinstance(data.get("invocations"), list):
            raise ValueError("unsupported performance schema")
        for row in data["epochs"]:
            if not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] < 1:
                raise ValueError("invalid epoch record")
            for split in ("train", "validation"):
                detail = row.get(split)
                if detail is not None:
                    if not isinstance(detail, dict) or not isinstance(detail.get("durations"), dict) or not isinstance(detail.get("counts"), dict):
                        raise ValueError("invalid split record")
                    values = [detail.get("seconds"), *detail["durations"].values()]
                    if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
                        raise ValueError("invalid split duration")
                    if any(type(value) is not int or value < 0 for value in detail["counts"].values()):
                        raise ValueError("invalid operation count")
        for row in data["invocations"]:
            if not isinstance(row, dict):
                raise ValueError("invalid invocation record")
            seconds = row.get("seconds")
            if seconds is not None and (type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0):
                raise ValueError("invalid invocation duration")
            breakdown = row.get("breakdown")
            if breakdown is not None and (not isinstance(breakdown, dict) or any(
                type(value) not in (int, float) or not math.isfinite(value) or value < 0
                for value in breakdown.values()
            )):
                raise ValueError("invalid invocation breakdown")
        if completed_epoch is not None:
            seen = set()
            epochs = []
            for row in data["epochs"]:
                number = row.get("epoch")
                if type(number) is int and 0 < number <= completed_epoch and number not in seen:
                    epochs.append(row)
                    seen.add(number)
            data["epochs"] = epochs
            for invocation in data["invocations"]:
                if invocation.get("end_epoch", 0) > completed_epoch:
                    invocation["status"] = "interrupted"
                    invocation["end_epoch"] = completed_epoch
                    invocation["seconds"] = None
                    invocation["breakdown"] = None
        return data
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        warnings.warn(f"Cannot load optional performance record {path}: {exc}", UserWarning)
        return None


def write_performance(directory, data):
    """Atomically replace the optional sidecar without affecting checkpoints."""
    path = Path(directory)
    try:
        temporary = path / "performance.tmp"
        temporary.write_text(json.dumps(data, indent=2, allow_nan=False))
        temporary.replace(path / "performance.json")
    except (OSError, ValueError, TypeError) as exc:
        warnings.warn(f"Cannot write optional performance record: {exc}", UserWarning)
