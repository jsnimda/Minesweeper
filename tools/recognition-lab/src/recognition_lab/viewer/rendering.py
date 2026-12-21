"""Skia drawing shared by the image viewer and desktop overlay."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
import math

import skia

from .annotation_placement import Annotation, overlapping_annotations, place_annotations
from .selection import AnnotationHit, bracket_dimensions, valid_bounds
from ..recognition.state import ResultId
from ..inspection.cell_inspection import CELL_SIZE
from ..inspection.observation_view import canvas_bounds, INITIAL_COLOR, RETRY_COLOR

DETECTION_COLORS = {'game_region': 0xffe75c32, 'game_content': 0xff21a878, 'grid': 0xff1683c7, 'mine counter': 0xffb84669, 'timer': 0xff8a5abd, 'reset button': 0xffad6200}

COLORS = {'accepted': 0xff34d17b, 'rejected': 0xffff5c66}


@dataclass(frozen=True)
class RecognitionStyle:
    """Dimensions are physical pixels in screen mode, source pixels in image mode."""
    mode: str = 'screen'
    width: float = 1.0
    opacity: float = 1.0

    def __post_init__(self):
        if self.mode not in ('screen', 'image') or not math.isfinite(self.width) or self.width <= 0:
            raise ValueError('invalid recognition style')
        if not math.isfinite(self.opacity) or not 0 <= self.opacity <= 1:
            raise ValueError('invalid recognition opacity')

    def dimension(self, size, magnification):
        if not math.isfinite(magnification) or magnification <= 0:
            raise ValueError('invalid physical magnification')
        return size / magnification if self.mode == 'screen' else size

    def color(self, color):
        # Per-primitive opacity preserves existing alpha; overlaps accumulate.
        return (round(((color >> 24) & 255) * self.opacity) << 24) | (color & 0xffffff)


# Desktop uses the original source-pixel dimensions and full opacity.
DESKTOP_STYLE = RecognitionStyle('image', 2.0, 1.0)

@lru_cache(maxsize=1)
def label_typeface():
    """Resolve a named sans-serif face once, falling back to an installed family."""
    manager = skia.FontMgr.RefDefault()
    style = skia.FontStyle.Normal()
    for family in ('Arial', 'DejaVu Sans', 'Liberation Sans', 'sans-serif'):
        face = manager.matchFamilyStyle(family, style)
        if face is not None:
            return face
    for family in manager:
        face = manager.matchFamilyStyle(family, style)
        if face is not None:
            return face
    raise RuntimeError('No usable system font is available for recognition labels')


def current_numeric_labels(selection, image, pipeline):
    """Return current numeric labels in detection order, including empty predictions."""
    if selection.snapshot is None:
        return ()
    labels = []
    for index in range(len(selection.snapshot.result.detections)):
        value = selection.current_numeric_result(index, image, pipeline)
        if value is not None:
            labels.append((index, value.inference.text))
    return tuple(labels)


def scoped_detection_indices(result, scope=None):
    if result is None:
        return frozenset()
    indices = frozenset(range(len(result.detections)))
    return indices if scope is None or scope.detections is None else indices & scope.detections


def scoped_numeric_labels(labels, result, scope=None):
    allowed = scoped_detection_indices(result, scope)
    return tuple((index, text) for index, text in labels if index in allowed)


def renderable_observations(search, scope=None):
    if search is None or (scope is not None and not scope.allow_observations):
        return ()
    return tuple((index, observation) for index, observation in enumerate(search.observations)
                 if scope is None or scope.observation is None or scope.observation == index)


def rendering_availability(result, scope, numeric_labels, *, source_image, board=None):
    """Match viewer control availability to renderable primitives."""
    if not source_image:
        has_geometry = board is not None
        return dict.fromkeys(('detections', 'detection_labels', 'numeric', 'crops', 'tiles',
                              'initial_tiles', 'retry_tiles'), False) | {
            'boundaries': has_geometry, 'centers': has_geometry,
        }
    detection_indices = scoped_detection_indices(result, scope)
    grids = tuple(grid for index, grid in enumerate(result.grids if result is not None else ())
                  if scope is None or scope.grids is None or index in scope.grids)
    searches = tuple(grid.compact_result.boundary_search if grid.compact_result is not None else None
                     for grid in grids)
    observations = tuple((search, renderable_observations(search, scope)) for search in searches)
    initial = any(index in search.initial_indices for search, items in observations
                  if search is not None for index, _ in items)
    retry = any(index not in search.initial_indices for search, items in observations
                if search is not None for index, _ in items)
    has_plan = bool(scope is not None and scope.plan_boxes)
    has_diagnostic_boxes = bool(scope is not None and scope.diagnostic_boxes)
    has_geometry = result is not None and any(grid.candidate_edges is not None for grid in result.grids)
    return {
        'detections': bool(result is not None and result.detections),
        'detection_labels': bool(detection_indices),
        'numeric': bool(scoped_numeric_labels(numeric_labels, result, scope)),
        'boundaries': has_geometry,
        'centers': has_geometry,
        'crops': has_diagnostic_boxes or any(grid.crop is not None for grid in grids),
        'tiles': has_plan or any(items for _, items in observations),
        'initial_tiles': has_plan or initial,
        'retry_tiles': retry,
    }


def grid_segments(edges):
    xs, ys = edges
    left, top, right, bottom = map(float, (xs[0], ys[0], xs[-1], ys[-1]))
    for x in map(float, xs):
        yield x, top, x, bottom
    for y in map(float, ys):
        yield left, y, right, y


def draw_inspection_detection_outlines(canvas, result, style, magnification, scope=None):
    """Draw source-image detection targets without repeating visible box strokes."""
    if result is None:
        return
    paint = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=1 / magnification)
    boxes = set()
    if style.opacity > 0:
        boxes.update(valid_bounds(result.detections[i].box) for i in scoped_detection_indices(result, scope))
    for detection in result.detections:
        box = valid_bounds(detection.box)
        if box is None or box in boxes:
            continue
        boxes.add(box)
        paint.setColor(DETECTION_COLORS.get(detection.name.lower(), 0xff167d86))
        canvas.drawRect(skia.Rect.MakeLTRB(*box), paint)


def annotation_metrics(text, font, font_size, pad, measurement_scale):
    ink = skia.Rect()
    width = font.measureText(text, bounds=ink) / measurement_scale + 2 * pad
    height = font_size + 2 * pad
    baseline = pad + font_size
    bounds = (min(0, pad + ink.left() / measurement_scale),
              min(0, baseline + ink.top() / measurement_scale),
              max(width, pad + ink.right() / measurement_scale),
              max(height, baseline + ink.bottom() / measurement_scale))
    return width, bounds


def numeric_label_x(box, width, image_width):
    return min(max(0., box[0]), max(0., image_width - width))


def numeric_label_position(box, width, height, image_size, occupied, *, bottom=True):
    """Place a label flush to a detection edge, staying in the image when possible."""
    image_width, image_height = image_size
    x = numeric_label_x(box, width, image_width)
    preferred = box[3] if bottom else box[1] - height
    alternate = box[1] - height if bottom else box[3]
    candidates = (preferred, alternate)
    def overlaps(top):
        return any(x < right and x + width > left and top < bottom and top + height > upper
                   for left, upper, right, bottom in occupied)
    for top in candidates:
        if 0 <= top and top + height <= image_height and not overlaps(top):
            return x, top
    for top in candidates:
        top = min(max(0., top), max(0., image_height - height))
        if not overlaps(top):
            return x, top
    return x, min(max(0., candidates[0]), max(0., image_height - height))


def draw_grid_geometry(canvas, edges, accepted, color, layers, style, magnification, dpr):
    interactive = dpr is not None
    dim = lambda size: style.dimension(size, magnification)
    color = style.color(color)
    stroke = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                        StrokeWidth=dim(style.width), Color=color)
    xs, ys = edges
    if layers.get('boundaries'):
        rejected = not accepted
        boundary_stroke = stroke
        if interactive and rejected:
            unit = dim(1)
            boundary_stroke = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style,
                                         StrokeWidth=dim(style.width), Color=color)
            boundary_stroke.setPathEffect(skia.DashPathEffect.Make([7*unit, 4*unit], 0))
        if interactive:
            boundary_stroke.setStrokeWidth(dim(1.5 * dpr) if style.mode == 'screen' else 1.5)
            canvas.drawRect(skia.Rect.MakeLTRB(float(xs[0]), float(ys[0]), float(xs[-1]), float(ys[-1])), boundary_stroke)
            boundary_stroke.setStrokeWidth(dim(style.width))
        for segment in grid_segments(edges):
            canvas.drawLine(*segment, stroke)

    if interactive and layers.get('centers'):
        unit = 1 / magnification
        minimum_span = 13 * unit
        radius = minimum_span / 2
        marker = skia.Paint(AntiAlias=True, StrokeWidth=3 * unit, Color=color)
        x_centers = tuple((left + right) / 2 for left, right in pairwise(map(float, xs))
                          if right - left >= minimum_span)
        for top, bottom in pairwise(map(float, ys)):
            if bottom - top < minimum_span:
                continue
            y = (top + bottom) / 2
            for x in x_centers:
                canvas.drawLine(x - radius, y, x + radius, y, marker)
                canvas.drawLine(x, y - radius, x, y + radius, marker)


def draw_recognized_board_geometry(canvas, recognition, layers, style, magnification, dpr):
    board = recognition.board
    compact = recognition.grid.compact_result
    edges = (range(0, (board.columns + 1) * CELL_SIZE, CELL_SIZE),
             range(0, (board.rows + 1) * CELL_SIZE, CELL_SIZE))
    draw_grid_geometry(canvas, edges, compact.accepted, COLORS.get(compact.status, 0xffffc34d),
                       layers, style, magnification, dpr)


def draw(canvas, result, layers, style=DESKTOP_STYLE, magnification=1.0, dpr=None,
         numeric_labels=(), image_size=None, scope=None, *, boundary_overlay=None,
         snapshot=None, annotation_hits=None, annotation_opacity=1.0, overlap_opacity=0.6):
    if result is None:
        if dpr is not None:
            draw_boundary_diagnostics(canvas, boundary_overlay, style, magnification, dpr)
        return
    dim = lambda size: style.dimension(size, magnification)
    color_with_opacity = style.color
    stroke = skia.Paint(AntiAlias=True, Style=skia.Paint.kStroke_Style, StrokeWidth=dim(style.width))
    interactive = dpr is not None
    # Annotation sizes use logical pixels in screen mode; precision strokes use physical pixels.
    logical = lambda size: style.dimension(size * dpr, magnification) if interactive and style.mode == 'screen' else size
    font_size = logical(13) if interactive else dim(14)
    font = skia.Font(label_typeface(), font_size)
    # Skia measures glyph ink in the font's raster space. Match the physical
    # size used by the transformed canvas for screen-sized annotations.
    measurement_scale = magnification if interactive and style.mode == 'screen' else 1
    measurement_font = font if measurement_scale == 1 else font.makeWithSize(font_size * measurement_scale)
    reference_font = font.makeWithSize(13) if interactive else None
    occupied = []
    annotations = []

    pad = logical(3) if interactive else dim(3)
    height = font_size + 2 * pad

    def annotate(text, x, y, color, *, numeric_box=None, preferred_y_offset=0,
                 kind=None, index=None, subindex=None):
        if not interactive:
            baseline = max(dim(14), y + preferred_y_offset)
            occupied.append((x, baseline - font_size, x + font.measureText(text), baseline))
            canvas.drawString(text, x, baseline, font, skia.Paint(Color=color_with_opacity(color), AntiAlias=True))
            return

        width, bounds = annotation_metrics(text, measurement_font, font_size, pad, measurement_scale)
        # At 100% logical zoom one logical pixel spans one source pixel.
        reference_width, reference_bounds = annotation_metrics(text, reference_font, 13, 3, 1)
        reference_x = x
        anchor_y = y
        if numeric_box is not None:
            reference_x = numeric_label_x(numeric_box, reference_width, image_size[0])
            prefer_bottom = bool(layers.get('detection_labels', layers.get('detections', False)))
            preferred = numeric_label_position(numeric_box, width, height, image_size, (),
                                               bottom=prefer_bottom)
            anchor_y = numeric_box[3] if prefer_bottom else numeric_box[1]
        else:
            drawing_y = y + preferred_y_offset
            top = drawing_y - height
            preferred = (x, drawing_y + pad if top < 0 else top)
        r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
        foreground = 0xffffffff if numeric_box is not None or (299*r + 587*g + 114*b) < 150000 else 0xff000000
        identity = None
        if annotation_hits is not None and snapshot is not None:
            owner = (snapshot.detection_id(index) if kind in ('detection', 'numeric')
                     else snapshot.geometry_id(index))
            if owner is not None:
                identity = ResultId(owner.snapshot, kind, index, subindex)
        reference_span = (reference_x + reference_bounds[0], reference_x + reference_bounds[2])
        item = Annotation(text, color, foreground, bounds, (width, height),
                          preferred, anchor_y, reference_span)
        annotations.append((item, identity))

    def paint_label(text, x, top, width, height, color, foreground):
        canvas.drawRect(skia.Rect.MakeXYWH(x, top, width, height), skia.Paint(Color=color))
        canvas.drawString(text, x + pad, top + pad + font_size, font,
                          skia.Paint(Color=foreground, AntiAlias=True))

    def draw_numeric_labels():
        if layers.get('numeric') and image_size is not None:
            for index, text in scoped_numeric_labels(numeric_labels, result, scope):
                detection = result.detections[index]
                display = text if text else '(empty prediction)'
                color = 0xffb84669 if detection.name == 'mine_counter' else 0xff8a5abd
                if interactive:
                    annotate(display, *detection.box[:2], color, numeric_box=detection.box,
                             kind='numeric', index=index)
                else:
                    width = font.measureText(display) + 2 * pad
                    x, top = numeric_label_position(detection.box, width, height, image_size, occupied)
                    occupied.append((x, top, x + width, top + height))
                    paint_label(display, x, top, width, height,
                                color_with_opacity(color), color_with_opacity(0xffffffff))

    recognition_labels = not interactive or scope is None or scope.recognition_labels

    boxes_visible = layers.get('detections', False)
    # Desktop and callers without a label setting retain the coupled default.
    labels_visible = layers.get('detection_labels', boxes_visible) if interactive else boxes_visible
    labels_visible = labels_visible and recognition_labels
    if boxes_visible or labels_visible:
        if boxes_visible and interactive:
            stroke.setStrokeWidth(logical(2))
        for index in sorted(scoped_detection_indices(result, scope)):
            d = result.detections[index]
            detection_color = DETECTION_COLORS.get(d.name.lower(), 0xff167d86) if interactive else DETECTION_COLORS.get(d.name.lower(), 0xff36cfff) if d.name.lower() in ('game_region', 'game_content') else 0xff36cfff
            if boxes_visible:
                stroke.setColor(color_with_opacity(detection_color))
                canvas.drawRect(skia.Rect.MakeLTRB(*d.box), stroke)
            if labels_visible:
                anchor_y = d.box[1] if interactive else d.box[1] - dim(3)
                annotate(f'{d.name} {d.confidence:.2f}', d.box[0], anchor_y, detection_color,
                         kind='detection', index=index)
        if boxes_visible and interactive:
            stroke.setStrokeWidth(dim(style.width))
    draw_numeric_labels()
    automatic = scope.automatic_diagnostic if interactive and scope is not None else None
    show_crops = layers.get('crops') or automatic == 'crops'
    for grid_index, grid in enumerate(result.grids):
        if scope is not None and scope.grids is not None and grid_index not in scope.grids:
            continue
        compact = grid.compact_result
        status = compact.status if compact is not None else 'rejected'
        color = COLORS.get(status, 0xffffc34d)
        stroke.setColor(color_with_opacity(color))
        if show_crops and grid.crop is not None and not (scope is not None and scope.diagnostic_boxes):
            canvas.drawRect(skia.Rect.MakeLTRB(*grid.crop.box), stroke)
        if (layers.get('tiles') or automatic == 'tiles') and compact is not None and compact.boundary_search is not None:
            search = compact.boundary_search
            initial = set(search.initial_indices)
            for index, observation in renderable_observations(search, scope):
                is_initial = index in initial
                if automatic != 'tiles' and not layers.get('initial_tiles' if is_initial else 'retry_tiles', True):
                    continue
                tile_color = INITIAL_COLOR if is_initial else RETRY_COLOR
                stroke.setColor(color_with_opacity(tile_color))
                box = canvas_bounds(observation.prepared)
                canvas.drawRect(skia.Rect.MakeLTRB(*box), stroke)
                if interactive:
                    annotate(f'Obs {index} · {"initial" if is_initial else "retry"}', *box[:2], tile_color,
                             kind='observation', index=grid_index, subindex=index)
            stroke.setColor(color_with_opacity(color))
        edges = grid.candidate_edges
        if edges is None:
            continue
        xs, ys = edges
        if not interactive:
            draw_grid_geometry(canvas, edges, compact.accepted, color, layers, style, magnification, dpr)
        if not recognition_labels or (scope is not None and not layers.get('boundaries')):
            continue
        board_label = (' accepted board' if compact.accepted else ' candidate extent') if interactive else ''
        annotate(f'{len(ys)-1}×{len(xs)-1}{board_label} board: {status}',
                 float(xs[0]), float(ys[0]), color, preferred_y_offset=-dim(4),
                 kind='geometry', index=grid_index)
    if scope is not None:
        stroke.setColor(color_with_opacity(0xff72aaff))
        if show_crops:
            for box in scope.diagnostic_boxes:
                canvas.drawRect(skia.Rect.MakeLTRB(*box), stroke)
        if automatic == 'plan' or (layers.get('tiles') and layers.get('initial_tiles')):
            for box in scope.plan_boxes or ():
                canvas.drawRect(skia.Rect.MakeLTRB(*box), stroke)

    if interactive:
        draw_boundary_diagnostics(canvas, boundary_overlay, style, magnification, dpr)
        if layers.get('boundaries') or layers.get('centers'):
            for grid in result.grids:
                if (edges := grid.candidate_edges) is not None:
                    compact = grid.compact_result
                    draw_grid_geometry(canvas, edges, compact.accepted, COLORS.get(compact.status, 0xffffc34d),
                                       layers, style, magnification, dpr)
        # Place in source anchor order and paint in the existing layer order.
        items = [item for item, _ in annotations]
        origins = place_annotations(items)
        painted_bounds = []
        for item, (x, y) in zip(items, origins):
            left, top, right, bottom = item.bounds
            painted_bounds.append((x + left, y + top, x + right, y + bottom))
        overlapping = overlapping_annotations(painted_bounds)
        for index, ((item, identity), (x, y), bounds) in enumerate(zip(annotations, origins, painted_bounds)):
            opacity = annotation_opacity * (overlap_opacity if index in overlapping else 1)
            alpha = round(255 * opacity)
            if not alpha:
                continue
            # Composite the text and background together before applying opacity.
            if alpha < 255:
                saved = canvas.saveLayerAlpha(skia.Rect.MakeLTRB(*bounds), alpha)
            paint_label(item.text, x, y, *item.background_size, item.color, item.foreground)
            if alpha < 255:
                canvas.restoreToCount(saved)
            if identity is not None:
                annotation_hits.append(AnnotationHit(bounds, identity))


def draw_selection(canvas, bounds, magnification, dpr, opacity):
    """Contrasting logical-pixel corner brackets in source-image coordinates."""
    bounds = valid_bounds(bounds)
    if bounds is None or opacity <= 0:
        return
    length, outer_width, inner_width = bracket_dimensions(magnification, dpr)
    x1, y1, x2, y2 = bounds
    dx, dy = min(length, (x2-x1)/2), min(length, (y2-y1)/2)
    segments = [(x1, y1, x1+dx, y1), (x1, y1, x1, y1+dy),
                (x2, y1, x2-dx, y1), (x2, y1, x2, y1+dy),
                (x1, y2, x1+dx, y2), (x1, y2, x1, y2-dy),
                (x2, y2, x2-dx, y2), (x2, y2, x2, y2-dy)]
    alpha = round(255 * opacity) << 24
    for color, width in ((alpha | 0x000000, outer_width), (alpha | 0xffffff, inner_width)):
        paint = skia.Paint(Color=color, StrokeWidth=width, AntiAlias=True)
        for segment in segments:
            canvas.drawLine(*segment, paint)


def draw_boundary_diagnostics(canvas, overlay, style, magnification, dpr):
    """Optional source-view-only diagnostic reference lines, never desktop output."""
    if overlay is None or style.opacity <= 0:
        return
    width = style.dimension(2*dpr if style.mode == 'screen' else 2, magnification)
    colors = {'stored_peak': 0xff39ad79, 'diagnostic_peak': 0xffb778dc,
              'vote': 0xffe49a43, 'consensus': 0xff38d9ed}
    for bounds, selected in overlay.boxes:
        if selected:
            continue
        paint = skia.Paint(Color=style.color(0xff72aaff), AntiAlias=True,
                           Style=skia.Paint.kStroke_Style, StrokeWidth=width)
        canvas.drawRect(skia.Rect.MakeLTRB(*bounds), paint)
    # Draw consensus last, so its reference line remains visible; overlapping
    # vote positions are still reported individually in the panel.
    for segment, kind in overlay.lines:
        paint = skia.Paint(Color=style.color(colors[kind]), AntiAlias=True,
                           StrokeWidth=width*(1.5 if kind == 'consensus' else 1.0))
        canvas.drawLine(*segment, paint)


def draw_boundary_selection(canvas, overlay, style, magnification, dpr):
    if overlay is None or style.opacity <= 0:
        return
    for bounds, selected in overlay.boxes:
        if selected:
            draw_selection(canvas, bounds, magnification, dpr, style.opacity)
