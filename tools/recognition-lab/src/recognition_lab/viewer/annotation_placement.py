"""Vertical spacing for source-view annotations."""
from dataclasses import dataclass
from math import nextafter, inf


@dataclass(frozen=True)
class Annotation:
    text: str
    color: int
    foreground: int
    bounds: tuple  # Background and glyph ink union relative to the preferred origin.
    background_size: tuple
    preferred_origin: tuple
    anchor_y: float  # Source y before any text offset or fallback.
    reference_span: tuple  # Absolute source x interval at 100% logical zoom.


def bounds_overlap(first, second):
    left, top, right, bottom = first
    other_left, other_top, other_right, other_bottom = second
    return (max(left, other_left) < min(right, other_right)
            and max(top, other_top) < min(bottom, other_bottom))


def spans_overlap(first, second):
    return max(first[0], second[0]) < min(first[1], second[1])


def place_annotations(annotations):
    """Resolve collisions downward, giving earlier source anchors priority."""
    origins = [item.preferred_origin for item in annotations]
    placed = []
    # Python's stable sort keeps submission order for equal source anchors.
    for index in sorted(range(len(annotations)), key=lambda i: annotations[i].anchor_y):
        item = annotations[index]
        x, y = item.preferred_origin
        left, top, right, bottom = item.bounds
        while True:
            bounds = (x + left, y + top, x + right, y + bottom)
            clearance = max((earlier[3] for earlier, span in placed
                             if spans_overlap(item.reference_span, span) and bounds_overlap(bounds, earlier)),
                            default=None)
            if clearance is None:
                break
            y = clearance - top
            if y + top < clearance:
                # Round upward when subtraction and addition leave a residual overlap.
                y = nextafter(y, inf)
        origins[index] = x, y
        placed.append((bounds, item.reference_span))
    return origins


def overlapping_annotations(bounds):
    """Return the indices of both participants in each positive-area intersection."""
    overlapping = set()
    for index, rect in enumerate(bounds):
        for earlier in range(index):
            if bounds_overlap(rect, bounds[earlier]):
                overlapping.update((index, earlier))
    return overlapping
