"""Source-space selection and logical-pointer policies, independent of Qt."""
from dataclasses import dataclass
import math

from ..inspection.observation_view import canvas_bounds
from ..recognition.state import ResultId, SOLVER_KINDS


@dataclass(frozen=True)
class AnnotationHit:
    """A selectable annotation in the source canvas, in painting order."""
    bounds: tuple[float, float, float, float]
    identity: ResultId
    cell: tuple[int, int] | None = None


def hit_annotation(annotations, snapshot, x, y):
    if snapshot is not None:
        for annotation in reversed(annotations):
            left, top, right, bottom = annotation.bounds
            if left <= x < right and top <= y < bottom and snapshot.node(annotation.identity) is not None:
                return annotation


def valid_bounds(bounds):
    try:
        x1, y1, x2, y2 = bounds
        if all(math.isfinite(v) for v in (x1, y1, x2, y2)) and x2 > x1 and y2 > y1:
            return (x1, y1, x2, y2)
    except (TypeError, ValueError):
        pass
    return None


def image_point(transform, point, image_size):
    if image_size is None:
        return None
    x, y = transform.to_image(*point)
    if math.isfinite(x) and math.isfinite(y) and 0 <= x < image_size[0] and 0 <= y < image_size[1]:
        return x, y
    return None


def hit_detection(snapshot, transform, point, image_size, detections_visible):
    """Smallest containing visible box wins; original detection order breaks ties."""
    source = image_point(transform, point, image_size)
    if snapshot is None or source is None or not detections_visible:
        return None
    x, y = source
    candidates = []
    for index, detection in enumerate(snapshot.result.detections):
        box = valid_bounds(detection.box)
        if box is not None and box[0] <= x <= box[2] and box[1] <= y <= box[3]:
            candidates.append(((box[2]-box[0]) * (box[3]-box[1]), index))
    return snapshot.detection_id(min(candidates)[1]) if candidates else None


def geometry_extent(grid):
    """Existing screenshot-space hypothesis edges; never derive extent from lattice."""
    edges = grid.candidate_edges
    if edges is not None:
        xs, ys = edges
        if len(xs) and len(ys):
            return valid_bounds((xs[0], ys[0], xs[-1], ys[-1]))
    return None


def selection_region(snapshot, identity, layers=None):
    """Return screenshot bounds, optionally requiring a corresponding visible layer."""
    if snapshot is None or snapshot.node(identity) is None:
        return None
    if identity.kind in ('detection', 'numeric'):
        if layers is not None and not layers.get('detections'):
            return None
        return valid_bounds(snapshot.result.detections[snapshot.detection_index(identity)].box)
    if identity.kind in SOLVER_KINDS:
        return None
    tile = snapshot.prepared(identity)
    if tile is not None:
        # An explicit observation selection is visible even with layout layers off.
        return valid_bounds(canvas_bounds(tile))
    if identity.kind == 'plan':
        return valid_bounds(snapshot.resolve(identity).prepared.requested_box)
    if identity.kind == 'preliminary':
        return valid_bounds(snapshot.resolve(identity).domain)
    grid = snapshot.grid(identity)
    if grid is None:
        return None
    extent = geometry_extent(grid)
    board_visible = layers is None or layers.get('boundaries')
    if extent is not None and board_visible:
        return extent
    if layers is None or layers.get('crops'):
        return valid_bounds(grid.crop.box)
    return None


def is_drag(start, point, threshold=4.0):
    """Threshold and coordinates are logical pixels; crossing is irreversible per gesture."""
    return math.hypot(point[0] - start[0], point[1] - start[1]) >= threshold


def bracket_dimensions(magnification, dpr):
    """10, 3 and 1.5 logical pixels expressed in source coordinates."""
    if not all(math.isfinite(v) and v > 0 for v in (magnification, dpr)):
        raise ValueError('magnification and DPR must be positive and finite')
    factor = dpr / magnification
    return 10 * factor, 3 * factor, 1.5 * factor
