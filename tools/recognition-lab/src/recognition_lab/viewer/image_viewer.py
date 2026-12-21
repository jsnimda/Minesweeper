"""Reusable Skia image viewer in logical widget coordinates."""
import math

import numpy as np
import skia
from PIL import Image
from PySide6.QtCore import QEvent, QPoint, Qt, Signal
from PySide6.QtGui import QCursor, QImage, QPainter, QPixmap
from PySide6.QtWidgets import QWidget

from .sampling import SamplingConfig, select_sampling
from .sampling_image import SamplingImage
from .pixel_inspection import inspect_pixel
from .selection import hit_annotation, is_drag
from .minimap import Minimap, centered_transform
from .viewport import (ViewportTransform, WHEEL_STEP_FACTOR, clamp_magnification,
                       logical_scale, physical_scale, reanchor_viewport,
                       wheel_factor, zoom_by_factor, visible_pixel_grid, fit_region)


def surface_pixmap(surface):
    """Copy premultiplied RGBA pixels so the pixmap owns its data."""
    snapshot = surface.makeImageSnapshot()
    pixels = snapshot.toarray(colorType=skia.ColorType.kRGBA_8888_ColorType, alphaType=skia.AlphaType.kPremul_AlphaType)
    h, w = pixels.shape[:2]
    return QPixmap.fromImage(QImage(pixels.data, w, h, pixels.strides[0], QImage.Format.Format_RGBA8888_Premultiplied).copy())


def image_sampling(mode):
    """Select Skia sampling for the source image only."""
    filters = {'nearest': skia.FilterMode.kNearest, 'smooth': skia.FilterMode.kLinear}
    if mode not in filters:
        raise ValueError('unknown image sampling mode')
    return skia.SamplingOptions(filters[mode])


class ImageViewer(QWidget):
    transform_changed = Signal(object)
    magnification_changed = Signal(float)  # physical pixels per source pixel
    cursor_changed = Signal(object)
    cursor_left = Signal()
    clicked = Signal(object)  # viewer-local logical position
    range_clicked = Signal(object)  # Shift-click; ordinary pan gestures are unchanged

    def __init__(self, parent=None):
        super().__init__(parent)
        self.transform = ViewportTransform()
        self.image = None
        self.image_size = None
        self.sampling_image = None
        self.source_image = None
        self.visualization = None
        self.contextual_evidence = None
        self._painted_annotations = ()
        self._annotation_view = None
        self.sampling_config = SamplingConfig()
        self.overlays_visible = True
        self.pixel_grid_visible = False
        self.mode = 'fit'
        self.drag = None
        self.drag_button = None
        self.drag_start = None
        self.dragging = False
        self.pointer = None
        self._pinch_anchor = None
        self._dpr = self.devicePixelRatioF()
        self._viewport_size = (self.width(), self.height())
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMinimumSize(200, 200)
        self.minimap = Minimap(self)
        self._viewport_origin = self.window_origin()
        self._navigation_transform = self.transform
        self._navigation_origin = self._viewport_origin
        self._ancestors = []
        self._watch_ancestors()

    def window_origin(self):
        """Canvas origin in top-level window logical coordinates."""
        point = self.mapTo(self.window(), QPoint())
        return point.x(), point.y()

    def _watch_ancestors(self):
        for widget in self._ancestors:
            widget.removeEventFilter(self)
        self._ancestors = []
        widget = self.parentWidget()
        while widget is not None:
            widget.installEventFilter(self)
            self._ancestors.append(widget)
            if widget.isWindow():
                break
            widget = widget.parentWidget()

    def eventFilter(self, watched, event):
        kind = event.type()
        if kind == QEvent.Type.ParentChange:
            self._watch_ancestors()
        if kind in (QEvent.Type.Move, QEvent.Type.ParentChange):
            self._sync_display()
        return super().eventFilter(watched, event)

    def _navigate(self, transform):
        self._viewport_origin = self._navigation_origin = self.window_origin()
        self._navigation_transform = transform
        self._apply_transform(transform)

    def set_image(self, image):
        """Replace the image, clear old visualization and enter fit mode."""
        if isinstance(image, np.ndarray):
            image = Image.fromarray(image)
        self.image_size = None if image is None else image.size
        self.visualization = None
        self.contextual_evidence = None
        self._painted_annotations = ()
        self._annotation_view = None
        self._clear_interaction()
        self.update_image_pixels(image)
        self.mode = 'fit'
        self.fit()
        self.update()

    def update_image_pixels(self, image):
        """Replace pixels in the current coordinate space without changing navigation."""
        self.source_image = None if image is None else image.convert('RGBA').copy()
        self.image = None if image is None else skia.Image.fromarray(np.asarray(self.source_image).copy())
        self.sampling_image = None if self.image is None else SamplingImage(self.image)
        self.minimap.set_source(self.source_image)
        self.update()

    def set_contextual_evidence(self, evidence):
        self.contextual_evidence = evidence
        self.cancel_pointer()
        self.invalidate_annotation_hits()
        self.update()

    def set_sampling_config(self, config):
        if not isinstance(config, SamplingConfig):
            raise TypeError('expected SamplingConfig')
        self.sampling_config = config
        self.update()

    def set_overlays_visible(self, visible):
        self.overlays_visible = bool(visible)
        self.update()

    def set_pixel_grid_visible(self, visible):
        self.pixel_grid_visible = bool(visible)
        self.update()

    def set_visualization(self, render):
        """Set a drawing callback that may return annotation hits in paint order."""
        self.visualization = render
        self._painted_annotations = ()
        self._annotation_view = None
        self.update()

    def invalidate_annotation_hits(self):
        """Discard hit targets from a visualization rendered with old settings."""
        self._painted_annotations = ()
        self._annotation_view = None
        self.update()

    def _annotation_view_key(self):
        return self.transform, self.width(), self.height(), self.devicePixelRatioF()

    def annotation_at(self, snapshot, point):
        """Resolve a logical widget point against the last matching paint."""
        # Source-space labels can extend past the image into the viewport margin.
        x, y = point
        if (self._annotation_view == self._annotation_view_key()
                and 0 <= x < self.width() and 0 <= y < self.height()):
            return hit_annotation(self._painted_annotations, snapshot, *self.transform.to_image(x, y))

    def _apply_transform(self, transform):
        if self.transform != transform:
            self._painted_annotations = ()
            self._annotation_view = None
        self.transform = transform
        self.update()
        self.transform_changed.emit(transform)
        self.magnification_changed.emit(self.magnification())
        self.refresh_cursor()

    def set_transform(self, transform):
        """Set an explicit logical transform and enter manual navigation mode."""
        if not isinstance(transform, ViewportTransform):
            raise TypeError('expected a ViewportTransform')
        self.mode = 'manual'
        self._navigate(transform)

    @property
    def tracked_dpr(self) -> float:
        """Device pixel ratio associated with the current viewport transform."""
        return self._dpr

    def magnification(self):
        """Return physical rendering pixels per source image pixel."""
        return physical_scale(self.transform.scale, self._dpr)

    def _center(self):
        return self.width() / 2, self.height() / 2

    def set_magnification(self, magnification, anchor=None):
        """Set bounded physical magnification around a logical viewport anchor."""
        if self.image is None:
            return
        self._sync_display()
        current = self.magnification()
        target = clamp_magnification(current, magnification)
        if target == current:
            return
        anchor = self._center() if anchor is None else anchor
        self.set_transform(self.transform.scaled_at(logical_scale(target, self._dpr), *anchor))

    def zoom_by(self, factor, anchor=None):
        """Apply a bounded multiplicative zoom, centered unless an anchor is supplied."""
        if self.image is None:
            return
        self._sync_display()
        anchor = self._center() if anchor is None else anchor
        transform = zoom_by_factor(self.transform, self._dpr, factor, anchor)
        if transform != self.transform:
            self.set_transform(transform)

    def center_on_image(self, x, y):
        if self.image is not None:
            self._sync_display()
            self.set_transform(centered_transform(self.transform, (self.width(), self.height()), (x, y)))

    def set_minimap_enabled(self, enabled):
        self.minimap.set_enabled(enabled)

    def fit(self):
        self.mode = 'fit'
        if self.image_size and self.width() > 0 and self.height() > 0:
            self._navigate(ViewportTransform.fit(*self.image_size, self.width(), self.height()))

    def fit_region(self, bounds):
        if self.image is not None:
            transform = fit_region(bounds, (self.width(), self.height()), self._dpr)
            if transform is not None:
                self.set_transform(transform)

    def actual_size(self):
        if self.image is not None:
            self._sync_display()
            self.set_transform(self.transform.scaled_at(logical_scale(1.0, self._dpr), *self._center()))

    def cancel_pointer(self):
        self.drag = None
        self.drag_button = None
        self.drag_start = None
        self.dragging = False
        self.unsetCursor()

    def _clear_interaction(self):
        self.cancel_pointer()
        self.pointer = None
        self._pinch_anchor = None
        self.unsetCursor()
        self.cursor_left.emit()

    def _cursor_position(self):
        """Return the actual cursor in viewer-local logical coordinates, if inside."""
        p = self.mapFromGlobal(QCursor.pos())
        return (float(p.x()), float(p.y())) if self.rect().contains(p) else None

    def _gesture_anchor(self, event, cursor):
        # Cursor-centering is our interaction policy; native event positions can
        # differ by platform. Both candidates are viewer-local logical points.
        if cursor is not None:
            return cursor
        p = event.position()
        x, y = p.x(), p.y()
        if math.isfinite(x) and math.isfinite(y) and 0 <= x < self.width() and 0 <= y < self.height():
            return (x, y)
        return None

    def inspect_at(self, x, y):
        """Inspect a viewer-local logical position against the original source."""
        if self.source_image is None:
            return None
        return inspect_pixel(self.source_image, *self.transform.to_image(x, y))

    def refresh_cursor(self):
        if self.pointer is not None and self.image is not None:
            self.cursor_changed.emit(self.inspect_at(*self.pointer))

    def _sync_display(self):
        """Project the latest navigation into the current canvas geometry."""
        size = (self.width(), self.height())
        origin = self.window_origin()
        dpr = self.devicePixelRatioF()
        old_size, old_origin, old_dpr = self._viewport_size, self._viewport_origin, self._dpr
        if (size, origin, dpr) == (old_size, old_origin, old_dpr) or min(size) <= 0:
            return
        self._viewport_size, self._viewport_origin, self._dpr = size, origin, dpr
        if self.pointer is not None:
            self.pointer = self._cursor_position()
            if self.pointer is None:
                self.cursor_left.emit()
        if self.image_size:
            if self.mode == 'fit' and (size != old_size or dpr != old_dpr):
                self.fit()
                return
            if dpr != old_dpr and min(old_size) > 0:
                self._navigate(reanchor_viewport(self.transform, old_size, size, old_dpr, dpr))
                return
            x, y = self._navigation_origin
            transform = self._navigation_transform.panned(x - origin[0], y - origin[1])
            if transform != self.transform:
                self._apply_transform(transform)
                return
        if size != old_size:
            self.minimap.refresh()
        self.refresh_cursor()

    def event(self, event):
        if not hasattr(self, '_ancestors'):
            return super().event(event)
        kind = event.type()
        if kind == QEvent.Type.NativeGesture and self.image is not None:
            gesture = event.gestureType()
            if gesture == Qt.NativeGestureType.BeginNativeGesture:
                self.cancel_pointer()
                self._pinch_anchor = self._gesture_anchor(event, self._cursor_position())
                event.accept()
                return True
            if gesture == Qt.NativeGestureType.ZoomNativeGesture:
                self.cancel_pointer()
                cursor = self._cursor_position()
                self.pointer = cursor
                if cursor is None:
                    self.cursor_left.emit()
                if self._pinch_anchor is None:
                    self._pinch_anchor = self._gesture_anchor(event, cursor)
                # Qt reports an incremental fractional change: 0.1 means +10%.
                factor = 1.0 + event.value()
                if self._pinch_anchor is not None and math.isfinite(factor) and factor > 0:
                    self.zoom_by(factor, self._pinch_anchor)
                self.refresh_cursor()
                event.accept()
                return True
            if gesture == Qt.NativeGestureType.EndNativeGesture:
                self._pinch_anchor = None
                event.accept()
                return True
        if kind in (QEvent.Type.FocusOut, QEvent.Type.WindowDeactivate, QEvent.Type.UngrabMouse, QEvent.Type.Hide):
            self._clear_interaction()
        result = super().event(event)
        if kind == QEvent.Type.ParentChange:
            self._watch_ancestors()
        if kind in (QEvent.Type.DevicePixelRatioChange, QEvent.Type.ScreenChangeInternal,
                    QEvent.Type.Show, QEvent.Type.Move, QEvent.Type.Resize, QEvent.Type.ParentChange):
            self._sync_display()
        return result

    def paintEvent(self, event):
        # Catch geometry applied through a hidden or deferred ancestor layout.
        self._sync_display()
        self._painted_annotations = ()
        self._annotation_view = None
        if self.width() <= 0 or self.height() <= 0: return
        dpr = self.devicePixelRatioF()
        surface = skia.Surface(max(1, round(self.width()*dpr)), max(1, round(self.height()*dpr)))
        canvas = surface.getCanvas()
        canvas.clear(0xff272727)
        # The surface is physical pixels; all viewer and image transforms are logical.
        canvas.scale(dpr, dpr)
        if self.image is not None:
            tr = self.transform
            canvas.translate(tr.offset_x, tr.offset_y)
            canvas.scale(tr.scale, tr.scale)
            mode = select_sampling(self.sampling_config, tr.scale, dpr)
            self.sampling_image.draw(canvas, mode)
            if self.contextual_evidence is not None:
                self.contextual_evidence.draw(canvas, mode)
            # The pixel grid is above the source image, below heatmaps and vectors.
            elif self.overlays_visible and self.pixel_grid_visible:
                self._draw_pixel_grid(canvas, dpr)
            if self.contextual_evidence is None and self.visualization is not None:
                # Keep annotation placement and hit targets current while hiding their paint.
                canvas.save()
                if not self.overlays_visible:
                    canvas.clipRect(skia.Rect.MakeEmpty())
                self._painted_annotations = self.visualization(canvas, physical_scale(tr.scale, dpr), dpr) or ()
                canvas.restore()
                self._annotation_view = self._annotation_view_key()
        painter = QPainter(self)
        pixmap = surface_pixmap(surface); pixmap.setDevicePixelRatio(dpr)
        painter.drawPixmap(0, 0, pixmap)

    def _draw_pixel_grid(self, canvas, dpr):
        visible = visible_pixel_grid(self.transform, self.image_size,
                                     (self.width(), self.height()), dpr)
        if visible is None:
            return
        (left, top, right, bottom), (x0, x1), (y0, y1) = visible
        # A physical-pixel stroke; positions remain integer source boundaries.
        width = 1.0 / physical_scale(self.transform.scale, dpr)
        paint = skia.Paint(Color=0x99808080, StrokeWidth=width, AntiAlias=False)
        canvas.save()
        canvas.clipRect(skia.Rect.MakeXYWH(0, 0, *self.image_size))
        for x in range(x0, x1 + 1):
            canvas.drawLine(x, top, x, bottom, paint)
        for y in range(y0, y1 + 1):
            canvas.drawLine(left, y, right, y, paint)
        canvas.restore()

    def wheelEvent(self, event):
        if self.image is None:
            event.ignore()
            return
        self.cancel_pointer()
        pixel = event.pixelDelta()
        # A pixel-delta event takes precedence even when it is horizontal-only.
        pixel_present = not pixel.isNull()
        factor = wheel_factor(pixel.y(), 0 if pixel_present else event.angleDelta().y())
        if factor != 1:
            p = event.position()
            self.pointer = (p.x(), p.y())
            self.zoom_by(factor, self.pointer)
            self.refresh_cursor()
        event.accept()

    def keyPressEvent(self, event):
        if self.image is not None and not (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.MetaModifier)):
            if event.key() in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
                self.zoom_by(WHEEL_STEP_FACTOR)
                event.accept(); return
            if event.key() == Qt.Key.Key_Minus:
                self.zoom_by(1 / WHEEL_STEP_FACTOR)
                event.accept(); return
        super().keyPressEvent(event)

    def mousePressEvent(self, event):
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if self.drag is not None or event.buttons() != event.button():
            self.cancel_pointer()
            event.accept()
        elif self.image is not None and event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            p = event.position()
            self.drag = p
            self.drag_start = (p.x(), p.y())
            self.drag_button = event.button()
            self.dragging = event.button() == Qt.MouseButton.MiddleButton
            if self.dragging:
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseDoubleClickEvent(self, event):
        # The first click may select; the second must not start a dangling drag.
        self.cancel_pointer()
        event.accept()

    def mouseReleaseEvent(self, event):
        if event.button() == self.drag_button:
            p = event.position()
            click = (self.drag_button == Qt.MouseButton.LeftButton and not self.dragging
                     and not is_drag(self.drag_start, (p.x(), p.y())))
            self.cancel_pointer()
            if click:
                signal = self.range_clicked if event.modifiers() & Qt.KeyboardModifier.ShiftModifier else self.clicked
                signal.emit((p.x(), p.y()))
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event):
        p = event.position()
        self.pointer = (p.x(), p.y())
        if self.drag is not None:
            if not (event.buttons() & self.drag_button):
                self.cancel_pointer()
            else:
                if not self.dragging and is_drag(self.drag_start, self.pointer):
                    self.dragging = True
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
                    # Include the initial movement when the threshold is crossed.
                    dx, dy = p.x()-self.drag_start[0], p.y()-self.drag_start[1]
                elif self.dragging:
                    dx, dy = p.x()-self.drag.x(), p.y()-self.drag.y()
                else:
                    dx, dy = 0, 0
                if dx or dy:
                    self.set_transform(self.transform.panned(dx, dy))
                self.drag = p
        self.refresh_cursor()

    def leaveEvent(self, event):
        self.pointer = None
        self.cursor_left.emit()
        super().leaveEvent(event)
