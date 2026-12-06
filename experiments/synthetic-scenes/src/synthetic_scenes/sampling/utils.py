"""Generic sampling helpers with stable choice ordering."""
from collections.abc import Mapping
import math


def validate_weights(weights, allowed, label):
    if not isinstance(weights, Mapping) or not weights or not set(weights) <= allowed:
        raise ValueError(f'invalid {label} choices')
    try:
        valid = all(type(w) in (int, float) and math.isfinite(w) and w >= 0 for w in weights.values())
        total = sum(weights.values()) if valid else 0
        valid = valid and math.isfinite(total) and total > 0
    except OverflowError:
        valid = False
    if not valid:
        raise ValueError(f'{label} weights must be finite, nonnegative and have a positive total')



def choose(rng, weights, *, keys=None):
    if not isinstance(weights, Mapping):
        raise ValueError('distribution must be a weight mapping')
    validate_weights(weights, set(weights), "distribution")
    if keys is None:
        keys = sorted(weights)
    else:
        keys = tuple(keys)
        if len(keys) != len(weights) or set(keys) != set(weights):
            raise ValueError('distribution order must contain each choice exactly once')
    return rng.choices(keys, weights=[weights[key] for key in keys], k=1)[0]


