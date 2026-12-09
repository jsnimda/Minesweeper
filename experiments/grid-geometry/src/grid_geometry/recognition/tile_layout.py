"""Integer tile placement independent of model inference and decoding."""

from numbers import Integral


def tile_starts(length, tile, overlap):
    if length <= 0 or tile <= 0 or not 0 <= overlap < tile:
        raise ValueError('invalid tile layout')
    if length <= tile:
        return [0]
    starts = list(range(0, length - tile + 1, tile - overlap))
    if starts[-1] != length - tile:
        starts.append(length - tile)
    return starts


def adaptive_tile_starts(length, tile, overlap):
    """Minimum-count, evenly spaced tiles with at least ``overlap`` pixels."""
    if any(not isinstance(v, Integral) or isinstance(v, bool) for v in (length, tile, overlap)):
        raise ValueError('tile layout values must be integers')
    if length <= 0 or tile <= 0 or not 0 <= overlap < tile:
        raise ValueError('invalid tile layout')
    if length <= tile:
        return [0]
    distance = length - tile
    stride = tile - overlap
    intervals = (distance + stride - 1) // stride
    return [(i * distance + intervals // 2) // intervals for i in range(intervals + 1)]
