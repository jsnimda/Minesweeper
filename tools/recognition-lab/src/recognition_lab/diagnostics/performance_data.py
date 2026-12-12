"""Shared pure timing arithmetic and retained geometry workload measurements."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real, Integral

def valid_ms(value):
    return float(value) if isinstance(value, Real) and not isinstance(value, bool) and isfinite(value) and value >= 0 else None


def valid_count(value):
    return int(value) if isinstance(value, Integral) and not isinstance(value, bool) and value >= 0 else None


def sum_known(values):
    return sum(values) if all(value is not None for value in values) else None


def timing_remainder(parent, children):
    total = sum_known(children)
    if parent is None or total is None or total > parent:
        return None
    return parent - total


@dataclass(frozen=True)
class Workload:
    inputs: int | None
    passes: int | None
    payload: int | None
    dense_equivalent: int | None
    inference_ms: float | None
    preliminary_inputs: int | None
    final_inputs: int | None
    preliminary_reuse: int | None
    cache_hits: int | None
    initial_unique: int | None
    retry_unique: int | None
    unpredicted: int | None
    retry_prediction_requests: int | None


def grid_workload(grid):
    """Distinguish actual model inputs, predicted observations and cache hits."""
    diagnostics = grid.diagnostics
    inputs = valid_count(diagnostics.get('inference inputs'))
    passes = valid_count(diagnostics.get('forward passes'))
    payload = valid_count(diagnostics.get('prediction payload bytes'))
    interval = valid_ms(grid.timings.get('inference interval ms (inclusive)'))
    result = grid.compact_result
    if result is None or not hasattr(result, 'search'):
        return Workload(inputs, passes, payload, None, interval, *([None] * 8))
    trials = result.search.trials
    search = result.boundary_search
    initial = set(search.initial_indices) if search is not None else set()
    observations = search.observations if search is not None else ()
    # An exact preliminary reuse requires the same canvas shape. All model
    # inputs in this pipeline share a fixed canvas size; do not estimate if
    # the evidence or actual count fails to establish that invariant.
    sizes = {trial.prepared.image.size for trial in trials}
    sizes.update(obs.prepared.image.size for obs in observations if obs.predicted)
    final_inputs = result.final_model_calls
    reuse = result.reused_predictions
    dense = None
    if inputs == 0:
        dense = 0
    elif inputs == len(trials) + final_inputs and len(sizes) == 1:
        width, height = next(iter(sizes))
        dense = inputs * width * height * 9 * 4
    return Workload(inputs, passes, payload, dense, interval, len(trials), final_inputs, reuse,
                    search.reused_observations if search is not None else 0,
                    len(initial), len(observations) - len(initial),
                    sum(not obs.predicted for obs in observations),
                    search.additional_model_calls if search is not None else 0)


def combined_workload(workloads):
    """Aggregate measured grid counters without treating missing values as zero."""
    workloads = tuple(workloads)
    return Workload(**{name: sum_known([getattr(work, name) for work in workloads])
                       for name in Workload.__dataclass_fields__}) if workloads else None
