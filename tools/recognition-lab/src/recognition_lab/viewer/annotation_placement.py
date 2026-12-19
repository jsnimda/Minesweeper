"""Greedy placement for the viewer's movable, padded annotations."""
from dataclasses import dataclass
from math import ceil, floor


@dataclass(frozen=True)
class Annotation:
    text: str
    color: int
    foreground: int
    priority: int
    bounds: tuple  # Background and glyph ink union relative to the background origin.
    background_size: tuple
    positions: tuple


def place_annotations(annotations, viewport, source_per_logical_pixel):
    """Return origins in submission order, using stable priority order for reservations."""
    origins = [None] * len(annotations)
    buckets = {}
    # Source rectangles have the same intersections as screen rectangles under
    # the viewer's uniform scale. Size the spatial index in logical pixels.
    bucket_size = 64 * source_per_logical_pixel
    for index in sorted(range(len(annotations)), key=lambda i: annotations[i].priority):
        item = annotations[index]
        left, top, right, bottom = item.bounds
        width, height = right - left, bottom - top
        if viewport is not None:
            vx, vy, vr, vb = viewport
            if width > vr - vx or height > vb - vy:
                continue

        # Try unmodified positions before nudging them in from an edge. Limit
        # the nudge to one label extent so offscreen targets cannot collect at an edge.
        positions = item.positions
        if viewport is not None:
            nudged = []
            for x, y in positions:
                nx = min(max(x, vx - left), vr - right)
                ny = min(max(y, vy - top), vb - bottom)
                if (nx, ny) != (x, y) and abs(nx - x) <= width and abs(ny - y) <= height:
                    nudged.append((nx, ny))
            positions = (*positions, *nudged)

        for x, y in positions:
            rect = (x + left, y + top, x + right, y + bottom)
            l, t, r, b = rect
            if viewport is not None and (l < vx or t < vy or r > vr or b > vb):
                continue
            keys = [(col, row) for row in range(floor(t / bucket_size), ceil(b / bucket_size))
                    for col in range(floor(l / bucket_size), ceil(r / bucket_size))]
            if any(l < ar and al < r and t < ab and at < b
                   for key in keys for al, at, ar, ab in buckets.get(key, ())):
                continue
            origins[index] = x, y
            for key in keys:
                buckets.setdefault(key, []).append(rect)
            break
    return origins
