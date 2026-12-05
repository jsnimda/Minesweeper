"""Shared policy validation helpers."""
import math


def _range(value, name, maximum, *, ordered=True):
    if not isinstance(value, (tuple, list)) or len(value) != 2 or any(
        type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= maximum for v in value
    ) or (ordered and value[0] > value[1]):
        raise ValueError(f"Invalid range: {name}")
    return tuple(value)


def _number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"Invalid value: {name}")




def _finite_range(value, name, *, positive=False):
    """Validate an ordered finite range, optionally requiring positive endpoints."""
    if (not isinstance(value, (tuple, list)) or len(value) != 2
            or any(type(v) not in (int, float) or not math.isfinite(v) for v in value)
            or value[0] > value[1] or (positive and value[0] <= 0)):
        raise ValueError(f"Invalid range: {name}")
    return tuple(value)
