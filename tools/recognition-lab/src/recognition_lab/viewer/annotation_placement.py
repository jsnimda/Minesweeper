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


def place_annotations(annotations):
    """Keep preferred x and move each label down only as far as earlier overlapping spans require."""
    origins = [item.preferred_origin for item in annotations]
    placed = []
    for index in sorted(range(len(annotations)), key=lambda i: origins[i][1]):
        x, preferred_y = origins[index]
        left, top, right, bottom = annotations[index].bounds
        left, right = x + left, x + right
        y = max(preferred_y, max((lower - top for l, r, lower in placed
                                  if left < r and l < right), default=preferred_y))
        origins[index] = x, y
        placed.append((left, right, y + bottom))
    return origins
