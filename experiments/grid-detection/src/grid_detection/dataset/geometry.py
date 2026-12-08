"""Capture scaling and effective geometry of saved boards."""
import math


def _valid(value):
    return type(value) in (int, float) and math.isfinite(value)


def capture_scale(record):
    if record.get('augmentation_enabled') is False:
        return (1., 1.)
    scale = (record.get('augmentation') or {}).get('actual_scale')
    if isinstance(scale, (list, tuple)) and len(scale) == 2 and all(_valid(x) and x > 0 for x in scale):
        return tuple(scale)
    return None


def effective_geometry(record, board, x_field, y_field):
    scale = capture_scale(record)
    x, y = board.get(x_field), board.get(y_field)
    if scale and _valid(x) and _valid(y) and x > 0 and y > 0:
        return min(x * scale[0], y * scale[1])
    return None


