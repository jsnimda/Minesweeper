"""Vertical spacing for source-view annotations."""
from dataclasses import dataclass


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


def spans_overlap(first, second):
    return first[0] < second[1] and second[0] < first[1]


def place_annotations(annotations):
    """Keep preferred x and space eligible labels in source anchor order."""
    origins = [item.preferred_origin for item in annotations]
    placed = []
    # Python's stable sort keeps submission order for equal source anchors.
    for index in sorted(range(len(annotations)), key=lambda i: annotations[i].anchor_y):
        item = annotations[index]
        x, preferred_y = item.preferred_origin
        left, top, right, bottom = item.bounds
        span = (x + left, x + right)
        y = preferred_y
        for earlier_span, earlier_reference, earlier_bottom in placed:
            if spans_overlap(span, earlier_span) and spans_overlap(item.reference_span, earlier_reference):
                y = max(y, earlier_bottom - top)
        origins[index] = x, y
        placed.append((span, item.reference_span, y + bottom))
    return origins


def overlapping_annotations(bounds):
    """Return the indices of both participants in each positive-area intersection."""
    overlapping = set()
    for index, (left, top, right, bottom) in enumerate(bounds):
        for earlier in range(index):
            other_left, other_top, other_right, other_bottom = bounds[earlier]
            if (max(left, other_left) < min(right, other_right)
                    and max(top, other_top) < min(bottom, other_bottom)):
                overlapping.update((index, earlier))
    return overlapping
