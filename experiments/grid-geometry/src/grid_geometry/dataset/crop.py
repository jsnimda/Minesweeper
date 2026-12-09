"""Annotation-based known crop bounds in image coordinates."""

import math


def crop_bounds(metadata, size, padding):
    w, h = size
    if padding < 0:
        raise ValueError('padding must be nonnegative')
    known = metadata.get('known_box', (0, 0, w, h))
    if not (len(known) == 4 and all(math.isfinite(v) for v in known)
            and 0 <= known[0] < known[2] <= w and 0 <= known[1] < known[3] <= h):
        raise ValueError('invalid known_box')
    crop = metadata.get('crop_box', known)
    if not (len(crop) == 4 and all(math.isfinite(v) for v in crop)
            and crop[0] < crop[2] and crop[1] < crop[3]):
        raise ValueError('invalid crop_box')
    # Membership follows the existing half-integer pixel-center convention.
    box = (max(known[0], crop[0]-padding), max(known[1], crop[1]-padding),
           min(known[2], crop[2]+padding), min(known[3], crop[3]+padding))
    x0, y0, x1, y1 = (math.ceil(v-.5) for v in box)
    if x1-x0 < 2 or y1-y0 < 2:
        raise ValueError('empty or too small known crop')
    return x0, y0, x1, y1
