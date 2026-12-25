"""Interactive host execution timeline for retained recognition jobs."""
from bisect import bisect_left
from math import ceil

from PySide6.QtCore import QEvent, QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (QApplication, QAbstractScrollArea, QComboBox, QLabel,
                               QSizePolicy, QToolBar, QToolButton, QToolTip, QVBoxLayout, QWidget)

from .timeline_layout import Measurement, format_offset, TimelineRange, event_at, layout_trace, ruler_marks


_HOST_NOTE = ('Measured host wall-clock intervals only. Nested spans are inclusive; overlapping host '
              'calls do not establish GPU kernel overlap. Untimestamped durations and derived remainders '
              'appear only in the performance tree.')


_DRAG_INTERRUPTS = (QEvent.Type.Hide, QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate)


def _grips(left, right, offset, bounds=None):
    """Separate handles visually while keeping the actual endpoints fixed."""
    center = (left + right) / 2
    if bounds:
        low, high = bounds
        offset = min(offset, (high - low) / 2)
        center = min(max(center, low + offset), high - offset)
    return min(left, center - offset), max(right, center + offset)


def _part(x, left, right):
    radius = min(4, (right - left) / 3)
    if abs(x - left) <= radius:
        return 'left'
    if abs(x - right) <= radius:
        return 'right'
    return 'body' if left <= x <= right else 'outside'


class TimelineCanvas(QAbstractScrollArea):
    """Paint a fixed ruler/labels and scroll measured bars in logical Qt pixels."""
    span_clicked = Signal(int)
    view_changed = Signal()
    measurement_changed = Signal()
    measuring = False
    measurement = None
    _pending = None
    _snapped = ()
    HEADER = 26
    ROW = 24
    PAN_STEPS = 1_000_000_000

    def __init__(self):
        super().__init__()
        self.trace = None
        self.historical = False
        self.lanes = self.visible_lanes = ()
        self.events = {}
        self.max_depth = None
        self.selected_span_id = None
        self.time_range = TimelineRange.fit(0.)
        self._syncing_scrollbars = False
        self._drag = None
        self._vertical_fraction = 0.
        self.setMinimumHeight(20)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.horizontalScrollBar().valueChanged.connect(self._pan_changed)
        self.verticalScrollBar().setSingleStep(self.ROW)

    def _cancel_drag(self):
        self._drag = None
        self._pending = None
        self._snapped = ()
        self.viewport().unsetCursor()
        self.viewport().update()

    def set_measuring(self, enabled):
        self._cancel_drag()
        self.measuring = enabled

    def clear_measurement(self):
        self._cancel_drag()
        self._set_measurement(None)

    def _set_measurement(self, value):
        self.measurement = value
        self.viewport().update()
        self.measurement_changed.emit()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape and (self._pending or self.measurement):
            if self._pending:
                original = self._pending[1]
                self._cancel_drag()
                self._set_measurement(original)
            else:
                self.clear_measurement()
            event.accept()
            return
        super().keyPressEvent(event)

    def set_trace(self, trace):
        self._cancel_drag()
        self._vertical_fraction = 0.
        QToolTip.hideText()
        if trace is None or self.trace is None or trace.id != self.trace.id:
            self.clear_measurement()
        self.trace = trace
        self.lanes = layout_trace(trace) if trace is not None else ()
        self.visible_lanes = self.lanes
        self._boundaries = {id(lane): sorted({t for e in lane.events for t in (e.start_ms, e.end_ms)})
                            for lane in self.lanes}
        self.events = {event.span.id: event for lane in self.lanes for event in lane.events}
        self.max_depth = None
        self.selected_span_id = None
        self.time_range = TimelineRange.fit(trace.root.duration_ms if trace is not None else 0.)
        self.verticalScrollBar().setValue(0)
        self._sync_scrollbars()
        self.viewport().update()
        self.view_changed.emit()

    def set_max_depth(self, depth):
        self._cancel_drag()
        self.max_depth = depth
        self.visible_lanes = tuple(lane for lane in self.lanes if depth is None or lane.depth <= depth)
        self._sync_scrollbars()
        self.viewport().update()
        self.view_changed.emit()

    def _sync_scrollbars(self):
        if self._syncing_scrollbars:
            return
        self._syncing_scrollbars = True
        try:
            view = self.time_range
            horizontal = self.horizontalScrollBar()
            # Do not block rangeChanged: QAbstractScrollArea uses it for layout.
            maximum = round(self.PAN_STEPS * (1. - view.width_ms / view.extent_ms))
            horizontal.setRange(0, max(0, maximum))
            horizontal.setPageStep(max(1, self.PAN_STEPS - maximum))
            horizontal.setSingleStep(max(1, horizontal.pageStep() // 10))
            horizontal.setValue(round(maximum * view.start_ms / (view.extent_ms - view.width_ms) if maximum else 0))
            vertical = self.verticalScrollBar()
            height = max(1, self.viewport().height() - self.HEADER)
            vertical.setPageStep(height)
            vertical.setRange(0, max(0, len(self.visible_lanes) * self.ROW - height))
        finally:
            self._syncing_scrollbars = False

    def resizeEvent(self, event):
        if self._pending or not self._drag:
            self._cancel_drag()
        super().resizeEvent(event)
        self._sync_scrollbars()

    def scrollContentsBy(self, dx, dy):
        # The ruler and left label column stay fixed rather than scrolling pixels.
        self.viewport().update()

    def _pan_changed(self, value):
        if self._syncing_scrollbars:
            return
        view = self.time_range
        self._set_range(view.pan_to(value * (view.extent_ms - view.width_ms) /
                                    max(1, self.horizontalScrollBar().maximum())))

    def _set_range(self, view):
        if view == self.time_range:
            return
        if self._pending or not self._drag:
            self._cancel_drag()
        self.time_range = view
        self._sync_scrollbars()
        self.viewport().update()
        self.view_changed.emit()

    def fit(self):
        self._set_range(TimelineRange.fit(self.trace.root.duration_ms if self.trace is not None else 0.))

    def zoom(self, factor, anchor=0.5):
        if self.trace is not None:
            self._set_range(self.time_range.zoom(factor, anchor))

    def select_span(self, span_id, *, reveal=False):
        if span_id == self.selected_span_id and not reveal:
            return
        self.selected_span_id = span_id
        for row, lane in enumerate(self.visible_lanes):
            selected = next((event for event in lane.events if event.span.id == span_id), None)
            if selected is None:
                continue
            self._set_range(self.time_range.reveal(selected.start_ms, selected.end_ms))
            vertical = self.verticalScrollBar()
            if row * self.ROW < vertical.value():
                vertical.setValue(row * self.ROW)
            elif (row + 1) * self.ROW > vertical.value() + vertical.pageStep():
                vertical.setValue((row + 1) * self.ROW - vertical.pageStep())
            break
        self.viewport().update()
        self.view_changed.emit()

    def _axis(self):
        width = self.viewport().width()
        left = min(158, max(56, width // 3))
        return left, max(left + 1, width - 8)

    def _x(self, time_ms):
        left, right = self._axis()
        return left + self.time_range.fraction(time_ms) * (right - left)

    def _hit(self, point):
        left, right = self._axis()
        if not left <= point.x() <= right or point.y() < self.HEADER:
            return None
        row = int((point.y() - self.HEADER + self.verticalScrollBar().value()) // self.ROW)
        if not 0 <= row < len(self.visible_lanes):
            return None
        view = self.time_range
        time = view.time_at((point.x() - left) / (right - left))
        value = event_at(self.visible_lanes[row], time, 3 * view.width_ms / (right - left))
        if value is not None and value.start_ms <= view.end_ms and value.end_ms >= view.start_ms:
            return value
        return None

    def _color(self, event):
        if event.span.status == 'failed':
            return QColor('#b54d4d')
        if event.depth == 0:
            return self.palette().mid().color()
        # Deterministic color per top-level branch, including all nested work.
        hues = (212, 152, 280, 32, 185, 330)
        return QColor.fromHsl(hues[(event.group_id - 1) % len(hues)], 135, 115)

    def paintEvent(self, event):
        painter = QPainter(self.viewport())
        try:
            self._paint(painter)
        finally:
            painter.end()

    def _paint(self, painter):
        palette = self.palette()
        width, height = self.viewport().width(), self.viewport().height()
        painter.fillRect(self.viewport().rect(), palette.base())
        painter.setPen(palette.text().color())
        if self.trace is None:
            painter.drawText(self.viewport().rect(), Qt.AlignmentFlag.AlignCenter, 'No recorded execution traces.')
            return
        left, right = self._axis()
        view = self.time_range
        font = painter.fontMetrics()
        scroll = self.verticalScrollBar().value()
        first = scroll // self.ROW
        last = min(len(self.visible_lanes), ceil((scroll + max(0, height - self.HEADER)) / self.ROW))
        rows = range(first, last)
        painter.save()
        painter.setClipRect(QRectF(0, self.HEADER, width, max(0, height - self.HEADER)))
        for row in rows:
            lane = self.visible_lanes[row]
            y = self.HEADER + row * self.ROW - scroll
            if row % 2:
                painter.fillRect(QRectF(0, y, width, self.ROW), palette.alternateBase())
            painter.setPen(palette.text().color())
            lane_label = lane.label
            label = font.elidedText(lane_label, Qt.TextElideMode.ElideRight, max(0, left - 10))
            painter.drawText(QRectF(5, y, left - 10, self.ROW), Qt.AlignmentFlag.AlignVCenter, label)
        ticks = tuple(ruler_marks(view, right - left, font))
        grid_pen = QColor(palette.mid().color()); grid_pen.setAlpha(85)
        painter.setPen(grid_pen)
        for time, label in ticks:
            grid_pen.setAlpha(85 if label else 35)
            painter.setPen(grid_pen)
            x = self._x(time)
            painter.drawLine(QPointF(x, self.HEADER), QPointF(x, height))
        painter.setClipRect(QRectF(left, self.HEADER, right - left, max(0, height - self.HEADER)),
                            Qt.ClipOperation.IntersectClip)
        if self.measurement:
            a, b = self._marks()
            painter.fillRect(QRectF(a, self.HEADER, b - a, height), QColor(218, 139, 22, 42))
        for row in rows:
            lane = self.visible_lanes[row]
            y = self.HEADER + row * self.ROW - scroll + 3
            for value in lane.events:
                if value.end_ms < view.start_ms or value.start_ms > view.end_ms:
                    continue
                x0, x1 = self._x(value.start_ms), self._x(value.end_ms)
                color = self._color(value)
                selected = value.span.id == self.selected_span_id
                rect = QRectF(x0, y, x1 - x0, self.ROW - 6)
                if rect.width() < 1.:
                    # A subpixel or instantaneous span is a marker, not a fabricated duration.
                    painter.setPen(QPen(palette.highlight().color() if selected else color, 3 if selected else 1))
                    x = (x0 + x1) / 2
                    painter.drawLine(QPointF(x, y), QPointF(x, y + self.ROW - 6))
                    continue
                painter.fillRect(rect, color)
                if selected:
                    painter.setPen(QPen(palette.highlightedText().color(), 2))
                    if rect.width() > 2:
                        painter.drawRect(rect.adjusted(1, 1, -1, -1))
                    painter.setPen(QPen(palette.highlight().color(), 1))
                    painter.drawRect(rect)
                # Text can start at the visible left edge of a clipped long interval.
                tx0, tx1 = max(x0, left), min(x1, right)
                if tx1 - tx0 > 16:
                    text = value.span.name
                    if value.span.status in ('failed', 'rejected', 'cancelled'):
                        text += f' [{value.span.status}]'
                    if value.span.inputs is not None:
                        text += f' · {value.span.inputs:,} inputs'
                    painter.setPen(QColor('#ffffff') if color.lightness() < 145 else QColor('#101010'))
                    painter.drawText(QRectF(tx0 + 4, y, tx1 - tx0 - 8, self.ROW - 6),
                                     Qt.AlignmentFlag.AlignVCenter,
                                     font.elidedText(text, Qt.TextElideMode.ElideRight, int(tx1 - tx0 - 8)))
        if self.measurement:
            for x in self._marks():
                if left <= x <= right:
                    color = QColor('#e39218')
                    painter.setPen(QPen(color, 2 if x in self._snapped else 1))
                    painter.drawLine(QPointF(x, self.HEADER), QPointF(x, height))
            if self.measuring:
                for x in self._measurement_grips():
                    painter.fillRect(QRectF(x - 3, self.HEADER, 6, 10), QColor('#e39218'))
            for x in self._snapped:
                if left <= x <= right:
                    painter.fillRect(QRectF(x - 5, self.HEADER, 10, 5), palette.text())
        painter.restore()
        painter.fillRect(QRectF(0, 0, width, self.HEADER), palette.window())
        painter.setPen(palette.text().color())
        painter.drawText(QRectF(5, 0, left - 10, self.HEADER), Qt.AlignmentFlag.AlignVCenter,
                         font.elidedText('Host thread / depth', Qt.TextElideMode.ElideRight, left - 10))
        painter.save()
        painter.setClipRect(QRectF(left, 0, right - left, self.HEADER))
        previous = left - 6
        for time, label in ticks:
            x = self._x(time)
            painter.drawLine(QPointF(x, self.HEADER - (6 if label else 3)), QPointF(x, self.HEADER))
            label_width = font.horizontalAdvance(label) + 2
            label_x = min(max(left, x - label_width / 2), right - label_width)
            if label and label_x >= previous + 6:
                painter.drawText(QRectF(label_x, 0, label_width, self.HEADER - 6),
                                 Qt.AlignmentFlag.AlignCenter, label)
                previous = label_x + label_width
        painter.restore()
        painter.setPen(palette.mid().color())
        painter.drawLine(QPointF(left, 0), QPointF(left, height))
        painter.drawLine(QPointF(0, self.HEADER), QPointF(width, self.HEADER))

    def _marks(self):
        return self._x(self.measurement.start_ms), self._x(self.measurement.end_ms)

    def _measurement_grips(self):
        a, b = self._marks()
        left, right = self._axis()
        bounds = (left, right) if left <= a <= b <= right else None
        return _grips(a, b, 7, bounds)

    def _measurement_part(self, point):
        left, right = self._axis()
        if not (self.measuring and self.trace and left <= point.x() <= right and point.y() >= self.HEADER):
            return None
        return _part(point.x(), *self._measurement_grips()) if self.measurement else 'outside'

    def _measurement_cursor(self, part):
        if part is None:
            self.viewport().unsetCursor()
        else:
            self.viewport().setCursor(Qt.CursorShape.SizeAllCursor if part == 'body' else
                                      Qt.CursorShape.CrossCursor if part == 'outside' else
                                      Qt.CursorShape.SizeHorCursor)

    def _snap(self, point, modifiers):
        left, right = self._axis()
        view = self.time_range
        time = view.time_at((point.x() - left) / (right - left))
        if modifiers & Qt.KeyboardModifier.AltModifier:
            return time, None
        scroll = self.verticalScrollBar().value()
        row = int((point.y() - self.HEADER + scroll) // self.ROW)
        candidates = [(0., False), (self.trace.root.duration_ms, False)]
        last = ceil((scroll + self.viewport().height() - self.HEADER) / self.ROW)
        for index in range(scroll // self.ROW, min(last, len(self.visible_lanes))):
            times = self._boundaries[id(self.visible_lanes[index])]
            pos = bisect_left(times, time)
            candidates.extend((t, index == row) for t in times[max(0, pos - 1):pos + 1])
        choices = [(round(abs(self._x(t) - point.x()), 8), not local, t) for t, local in candidates
                   if left <= self._x(t) <= right and abs(self._x(t) - point.x()) <= 6]
        if choices:
            snapped = min(choices)[2]
            return snapped, self._x(snapped)
        return time, None

    def _measure_move(self, event):
        start, original, part, anchor, fixed_snap = self._pending
        point = event.position()
        if not self._drag and (point - start).manhattanLength() < QApplication.startDragDistance():
            return
        self._drag = True
        extent = self.trace.root.duration_ms
        if part == 'body':
            delta = (point.x() - start.x()) * self.time_range.width_ms / (self._axis()[1] - self._axis()[0])
            result = original.translate(delta, extent)
        else:
            time, moving_snap = self._snap(point, event.modifiers())
            self._snapped = tuple(x for x in (fixed_snap, moving_snap) if x is not None)
            result = Measurement.between(anchor, time, extent)
        self._set_measurement(result)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            point = event.position()
            part = self._measurement_part(point)
            if part:
                self.setFocus()
                QToolTip.hideText()
                anchor = fixed_snap = None
                if part == 'outside':
                    anchor, fixed_snap = self._snap(point, event.modifiers())
                elif part == 'left':
                    anchor = self.measurement.end_ms
                elif part == 'right':
                    anchor = self.measurement.start_ms
                self._pending = point, self.measurement, part, anchor, fixed_snap
                self._measurement_cursor(part)
                event.accept()
                return
            value = self._hit(event.position())
            if value is not None:
                self.span_clicked.emit(value.span.id)
                event.accept()
                return
        left, right = self._axis()
        if (self.trace and left <= event.position().x() <= right and
                event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton)):
            self._drag = (event.position().x(), self.time_range)
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event):
        if self._pending and event.button() == Qt.MouseButton.LeftButton:
            self._measure_move(event)
            clicked = None if self._drag else self._hit(self._pending[0])
            self._cancel_drag()
            if clicked:
                self.span_clicked.emit(clicked.span.id)
            event.accept()
            return
        if self._drag and not self._pending:
            self._cancel_drag()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        value = self._hit(event.position())
        if self.measuring:
            return self.mousePressEvent(event)
        if value and event.button() == Qt.MouseButton.LeftButton:
            self.span_clicked.emit(value.span.id)
            self._set_range(self.time_range.fit_interval(value.start_ms, value.end_ms))
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def mouseMoveEvent(self, event):
        if self._pending:
            self._measure_move(event)
            event.accept()
            return
        if self._drag:
            start, view = self._drag
            dx = start - event.position().x()
            if abs(dx) >= QApplication.startDragDistance() or self.viewport().cursor().shape() == Qt.CursorShape.ClosedHandCursor:
                self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
                left, right = self._axis()
                self._set_range(view.pan_pixels(dx, right - left))
            event.accept()
            return
        part = self._measurement_part(event.position())
        self._measurement_cursor(part)
        value = self._hit(event.position())
        if value is None:
            point = event.position()
            row = int((point.y() - self.HEADER + self.verticalScrollBar().value()) // self.ROW)
            if point.x() < self._axis()[0] and point.y() >= self.HEADER and 0 <= row < len(self.visible_lanes):
                lane = self.visible_lanes[row]
                label = f'{lane.label}\nThread ID: {lane.thread_id}'
                QToolTip.showText(event.globalPosition().toPoint(), label, self.viewport())
            else:
                QToolTip.hideText()
        else:
            span = value.span
            origin = 'axis origin' if self.historical else 'job start'
            duration = 'Duration' if self.historical else 'Wall time'
            lines = [span.name, f'{value.start_ms:.6f} – {value.end_ms:.6f} ms from {origin}',
                     f'{duration}: {span.duration_ms:.6f} ms', f'Thread: {span.thread_name} ({span.thread_id})',
                     f'Status: {span.status}']
            for label, metadata in (('Inputs', span.inputs), ('Forward calls', span.passes),
                                    ('Device', span.device), ('Error', span.error_type)):
                if metadata is not None:
                    lines.append(f'{label}: {metadata}')
            QToolTip.showText(event.globalPosition().toPoint(), '\n'.join(lines), self.viewport())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        if not self._drag and not self._pending:
            self.viewport().unsetCursor()
        QToolTip.hideText()
        super().leaveEvent(event)

    def event(self, event):
        if event.type() in _DRAG_INTERRUPTS:
            self._cancel_drag()
        return super().event(event)

    def viewportEvent(self, event):
        if event.type() in _DRAG_INTERRUPTS:
            self._cancel_drag()
        if event.type() == QEvent.Type.NativeGesture and self.trace:
            left, right = self._axis()
            x = event.position().x()
            gesture = event.gestureType()
            if left <= x <= right and gesture in (Qt.NativeGestureType.BeginNativeGesture,
                                                   Qt.NativeGestureType.EndNativeGesture,
                                                   Qt.NativeGestureType.ZoomNativeGesture):
                if gesture == Qt.NativeGestureType.ZoomNativeGesture and event.value() > -1:
                    self.zoom(1 + event.value(), (x - left) / (right - left))
                event.accept()
                return True
        return super().viewportEvent(event)

    def wheelEvent(self, event):
        if not self.trace:
            return super().wheelEvent(event)
        delta = event.pixelDelta()
        scale = 1.
        if delta.isNull():
            delta = event.angleDelta()
            scale = self.ROW / 120
        left, right = self._axis()
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.zoom(1.25 ** (delta.y() * scale / self.ROW),
                      (event.position().x() - left) / (right - left))
        else:
            self._set_range(self.time_range.pan_pixels(-delta.x() * scale, right - left))
            bar = self.verticalScrollBar()
            movement = self._vertical_fraction - delta.y() * scale
            bar.setValue(bar.value() + round(movement))
            self._vertical_fraction = movement - round(movement)
        event.accept()


class TimelineOverview(QWidget):
    """Cache the measured lanes independently of the moving viewport."""
    def __init__(self, canvas):
        super().__init__()
        self.canvas = canvas
        self.setFixedHeight(60)
        self.setMouseTracking(True)
        self._cache = None
        self._trace = canvas.trace
        self._drag = None
        canvas.measurement_changed.connect(self.update)
        canvas.view_changed.connect(self._view_changed)

    def _view_changed(self):
        if self._trace is not self.canvas.trace:
            self._trace = self.canvas.trace
            self._cache = None
            self.setToolTip('')
            self._cancel_drag()
        self.update()

    def _cancel_drag(self):
        self._drag = None
        self.unsetCursor()

    def event(self, event):
        if event.type() in _DRAG_INTERRUPTS:
            self._cancel_drag()
        return super().event(event)

    def _axis(self):
        margin = min(10, self.width() // 4)
        return margin, max(1, self.width() - 2 * margin)

    def _x(self, time):
        left, width = self._axis()
        return left + time / self.canvas.time_range.extent_ms * width

    def _window(self):
        view = self.canvas.time_range
        return self._x(view.start_ms), self._x(view.end_ms)

    def _background(self):
        lanes = self.canvas.visible_lanes
        ratio = self.devicePixelRatioF()
        image = QPixmap(ceil(self.width() * ratio), ceil(self.height() * ratio))
        image.setDevicePixelRatio(ratio)
        palette = self.palette()
        image.fill(palette.base().color())
        painter = QPainter(image)
        painter.setFont(self.font())
        # Dense lanes share a row. Paint the union of measured intervals at
        # their original offsets, with one color per merged activity row.
        rows = min(38, len(lanes))
        for index, lane in enumerate(lanes):
            row = index * rows // len(lanes)
            top = 2 + row * 38 // rows
            bottom = 2 + (row + 1) * 38 // rows
            height = bottom - top
            for event in lane.events:
                x = self._x(event.start_ms)
                color = palette.text().color() if len(lanes) > rows else self.canvas._color(event)
                painter.fillRect(QRectF(x, top, max(1, self._x(event.end_ms) - x),
                                        height - int(height > 1)), color)
        painter.setPen(palette.text().color())
        font = painter.fontMetrics()
        label = format_offset(self.canvas.trace.root.duration_ms)
        left, width = self._axis()
        available = max(0, width - font.horizontalAdvance('0') - 6)
        label = font.elidedText(label, Qt.TextElideMode.ElideLeft, available)
        if width >= font.horizontalAdvance('0'):
            painter.drawText(QRectF(left, 42, width, 18), Qt.AlignmentFlag.AlignLeft |
                             Qt.AlignmentFlag.AlignVCenter, '0')
            painter.drawText(QRectF(left, 42, width, 18), Qt.AlignmentFlag.AlignRight |
                             Qt.AlignmentFlag.AlignVCenter, label)
        self.setToolTip(f'0 – {format_offset(self.canvas.trace.root.duration_ms)}')
        painter.end()
        return image

    def paintEvent(self, event):
        painter = QPainter(self)
        if not self.canvas.trace:
            painter.fillRect(self.rect(), self.palette().base())
            painter.end()
            return
        lanes = self.canvas.visible_lanes
        key = (self.size(), self.devicePixelRatioF(), self.font().key(),
               self.palette().cacheKey(), self.canvas.palette().cacheKey())
        if self._cache is None or self._cache[0] is not lanes or self._cache[2] != key:
            self._cache = lanes, self._background(), key
        painter.drawPixmap(0, 0, self._cache[1])
        left, right = self._window()
        shade = self.palette().window().color()
        shade.setAlpha(150)
        painter.fillRect(QRectF(0, 0, left, 42), shade)
        painter.fillRect(QRectF(right, 0, self.width() - right, 42), shade)
        color = self.palette().highlight().color()
        painter.setPen(QPen(color, 2))
        painter.drawRect(QRectF(left, 1, right - left, 40))
        # Separate the visual grips without changing the exact window.
        for x in self._handles():
            half_width = min(2, self.width() / 12)
            painter.fillRect(QRectF(x - half_width, 13, 2 * half_width, 16), color)
        measurement = self.canvas.measurement
        if measurement:
            a, b = self._x(measurement.start_ms), self._x(measurement.end_ms)
            painter.fillRect(QRectF(a, 34, max(2, b - a), 5), QColor('#e39218'))
        painter.end()

    def _handles(self):
        return _grips(*self._window(), min(7, self._axis()[0] * .7))

    def _part(self, x):
        return _part(x, *self._handles())

    def mousePressEvent(self, event):
        if not self.canvas.trace or event.button() != Qt.MouseButton.LeftButton:
            return
        x = event.position().x()
        part = self._part(x)
        view = self.canvas.time_range
        if part == 'outside':
            left, width = self._axis()
            time = (x - left) * view.extent_ms / width
            self.canvas._set_range(view.pan_to(time - view.width_ms / 2))
            view = self.canvas.time_range
            part = 'body'
        self._drag = part, x, view
        self.setCursor(Qt.CursorShape.ClosedHandCursor if part == 'body' else Qt.CursorShape.SizeHorCursor)

    def mouseMoveEvent(self, event):
        if not self.canvas.trace:
            return
        x = event.position().x()
        if not self._drag:
            part = self._part(x)
            self.setCursor(Qt.CursorShape.SizeHorCursor if part in ('left', 'right') else
                           Qt.CursorShape.OpenHandCursor if part == 'body' else Qt.CursorShape.PointingHandCursor)
            return
        part, start, view = self._drag
        delta = (x - start) * view.extent_ms / self._axis()[1]
        if part == 'left':
            updated = view.resize_left(view.start_ms + delta)
        elif part == 'right':
            updated = view.resize_right(view.end_ms + delta)
        else:
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            updated = view.pan_to(view.start_ms + delta)
        self.canvas._set_range(updated)

    def mouseReleaseEvent(self, event):
        self._cancel_drag()


class TimelinePanel(QWidget):
    """Choose one retained trace; publish explicit user selections to the explorer."""
    span_selected = Signal(str, int)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        layout = QVBoxLayout(self); layout.setContentsMargins(4, 2, 4, 2); layout.setSpacing(2)
        controls = QToolBar(self)
        controls.setMovable(False)
        layout.addWidget(controls)
        self.jobs = QComboBox()
        self.jobs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.jobs.setMinimumContentsLength(5)
        self.jobs.setToolTip('Each retained job has its own time origin. Jobs are not concatenated.')
        self.jobs.addItem('No recorded jobs'); self.jobs.setEnabled(False)
        self.jobs.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        controls.addWidget(self.jobs)
        self.levels = QComboBox(); self.levels.setToolTip('Show hierarchy levels of each host thread.')
        controls.addWidget(self.levels)
        self.zoom_out = QToolButton(); self.zoom_out.setText('−'); self.zoom_out.setToolTip('Zoom out')
        self.zoom_in = QToolButton(); self.zoom_in.setText('+'); self.zoom_in.setToolTip('Zoom in (or Ctrl+wheel)')
        self.fit_button = QToolButton(); self.fit_button.setText('Fit'); self.fit_button.setToolTip('Fit the complete job')
        self.zoom_label = QLabel('1×'); self.zoom_label.setToolTip('Horizontal time zoom; drag the scrollbar to pan.')
        self.fit_selected = QToolButton()
        self.fit_selected.setText('Fit span')
        self.fit_selected.setToolTip('Fit selected operation')
        self.overview_toggle = QToolButton()
        self.overview_toggle.setText('Overview')
        self.overview_toggle.setCheckable(True)
        self.overview_toggle.setChecked(True)
        for control in (self.zoom_out, self.zoom_label, self.zoom_in, self.fit_button,
                        self.fit_selected, self.overview_toggle):
            controls.addWidget(control)
        self.note = QLabel('Host, not GPU'); self.note.setToolTip(_HOST_NOTE); controls.addWidget(self.note)
        self.canvas = TimelineCanvas(); self.canvas.setToolTip(_HOST_NOTE); layout.addWidget(self.canvas, 1)
        self.measure = controls.addAction('Measure')
        controls.insertAction(controls.actions()[0], self.measure)
        self.measure.setCheckable(True)
        self.measure.setToolTip('Drag to measure. Hold Option/Alt to bypass snapping.')
        self.measure.toggled.connect(self.canvas.set_measuring)
        self.clear_measurement = controls.addAction('Clear')
        self.clear_measurement.triggered.connect(self.canvas.clear_measurement)
        self.fit_measurement = controls.addAction('Fit range')
        self.fit_measurement.triggered.connect(self._fit_measurement)
        self.copy_measurement = controls.addAction('Copy')
        self.copy_measurement.triggered.connect(self._copy_measurement)
        self.readout = QLabel()
        self.readout.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        layout.insertWidget(1, self.readout)
        self.canvas.measurement_changed.connect(self._measurement_changed)
        self._measurement_changed()
        self.overview = TimelineOverview(self.canvas)
        layout.addWidget(self.overview)
        self.overview_toggle.toggled.connect(self.overview.setVisible)
        self.fit_selected.clicked.connect(self._fit_selected)
        self._traces = ()
        self._trace_labels = ()
        self._execution_ids = {}
        self._by_id = {}
        self.jobs.currentIndexChanged.connect(self._job_changed)
        self.levels.currentIndexChanged.connect(self._level_changed)
        self.zoom_out.clicked.connect(lambda: self.canvas.zoom(1 / 1.5))
        self.zoom_in.clicked.connect(lambda: self.canvas.zoom(1.5))
        self.fit_button.clicked.connect(self.canvas.fit)
        self.canvas.view_changed.connect(self._view_changed)
        self.canvas.span_clicked.connect(self._span_clicked)
        self._load_trace(None)

    @property
    def active_trace_id(self):
        return self.canvas.trace.id if self.canvas.trace is not None else None

    @property
    def selected_identity(self):
        span_id = self.canvas.selected_span_id
        return (self.active_trace_id, span_id) if span_id is not None else None

    def set_historical(self, historical):
        self.canvas.historical = historical
        note = ('Lifecycle and measured intervals use separate axes. Bounds indicate the display extent.'
                if historical else _HOST_NOTE)
        self.note.setToolTip(note)
        self.canvas.setToolTip(note)

    def view_state(self):
        return (self.canvas.trace, self.canvas.selected_span_id, self.canvas.max_depth,
                self.canvas.time_range, self.canvas.verticalScrollBar().value())

    def restore_view(self, view):
        old_trace, span, depth, time_range, vertical = view
        if old_trace is None or old_trace.id not in self._by_id:
            return
        self.select_span(old_trace.id, old_trace.root.id)
        trace = self._by_id[old_trace.id]
        self.canvas.select_span(span if any(value.id == span for value in trace.spans) else None)
        index = self.levels.findData(depth)
        self.levels.setCurrentIndex(max(0, index))
        if trace == old_trace:
            self.canvas._set_range(time_range)
            self.canvas.verticalScrollBar().setValue(vertical)

    def set_traces(self, traces, execution_ids=None):
        traces = tuple(traces)
        execution_ids = {trace.id: (execution_ids or {}).get(trace.id) for trace in traces}
        labels = []
        for trace in traces:
            name = trace.root.name
            identity = execution_ids.get(trace.id)
            if identity is not None and identity not in name.split(' · '):
                name = f'{name} · {identity}'
            suffix = '' if trace.root.status == 'bounds' else f' · {trace.root.duration_ms:.3f} ms'
            labels.append(f'{name}{suffix}')
        labels = tuple(labels)
        if traces == self._traces and labels == self._trace_labels and execution_ids == self._execution_ids:
            return
        old_trace = self.canvas.trace
        if self._execution_ids.get(self.active_trace_id) != execution_ids.get(self.active_trace_id):
            self.canvas.clear_measurement()
        self._execution_ids = execution_ids
        self._traces = traces
        self._trace_labels = labels
        self._by_id = {trace.id: trace for trace in traces}
        active = self._by_id.get(self.active_trace_id, traces[-1] if traces else None)
        with QSignalBlocker(self.jobs):
            self.jobs.clear()
            for trace, label in zip(traces, labels):
                self.jobs.addItem(label, trace.id)
            if active is not None:
                self.jobs.setCurrentIndex(self.jobs.findData(active.id))
            else:
                self.jobs.addItem('No recorded jobs')
        self.jobs.setEnabled(bool(traces))
        if active != old_trace:
            self._load_trace(active)

    def _load_trace(self, trace):
        with QSignalBlocker(self.levels):
            self.levels.clear()
            self.levels.addItem('All levels', -1)
            if trace is not None:
                self.canvas.set_trace(trace)
                depth = max((lane.depth for lane in self.canvas.lanes), default=0)
                for level in range(depth):
                    self.levels.addItem(f'Levels 0–{level}', level)
            else:
                self.canvas.set_trace(None)
        self.levels.setEnabled(self.levels.count() > 1)
        self._view_changed()

    def _job_changed(self, index):
        trace = self._by_id.get(self.jobs.itemData(index))
        self._load_trace(trace)
        if trace is not None:
            if trace.root.status != 'bounds':
                self.span_selected.emit(trace.id, trace.root.id)

    def _level_changed(self, index):
        value = self.levels.itemData(index)
        self.canvas.set_max_depth(None if value is None or value < 0 else value)

    def _selected_event(self):
        return self.canvas.events.get(self.canvas.selected_span_id)

    def _measurement_changed(self):
        value = self.canvas.measurement
        for action in (self.clear_measurement, self.fit_measurement, self.copy_measurement):
            action.setEnabled(value is not None)
        self.readout.setVisible(value is not None)
        if value:
            start, end, duration = map(format_offset, (value.start_ms, value.end_ms, value.duration_ms))
            self.readout.setText(f'Δ {duration}   ·   {start} – {end}')
            self.readout.setToolTip(f'Start {start} · End {end} · Duration {duration}')

    def _copy_measurement(self):
        value = self.canvas.measurement
        # Python's shortest round-trip decimal preserves the stored millisecond offsets.
        QApplication.clipboard().setText(
            f'Start {value.start_ms!r} ms · End {value.end_ms!r} ms · Duration {value.duration_ms!r} ms')

    def _fit_measurement(self):
        value = self.canvas.measurement
        self.canvas._set_range(self.canvas.time_range.fit_interval(value.start_ms, value.end_ms))

    def _fit_selected(self):
        event = self._selected_event()
        if event:
            self.canvas._set_range(self.canvas.time_range.fit_interval(event.start_ms, event.end_ms))

    def _view_changed(self):
        view = self.canvas.time_range
        active = self.canvas.trace is not None
        self.measure.setEnabled(active)
        self.fit_selected.setEnabled(self._selected_event() is not None)
        zoom = f'{view.zoom_factor:,.2f}'.rstrip('0').rstrip('.')
        self.zoom_label.setText(zoom + '×')
        self.zoom_out.setEnabled(active and view.zoom_factor > 1.)
        self.zoom_in.setEnabled(active and view.width_ms > view.minimum_ms)
        self.fit_button.setEnabled(active and view.zoom_factor > 1.)

    def _span_clicked(self, span_id):
        if self.active_trace_id is not None:
            self.span_selected.emit(self.active_trace_id, span_id)

    def select_span(self, trace_id=None, span_id=None, *, reveal=False):
        """Reflect the tree selection without emitting a second selection signal."""
        trace = self._by_id.get(trace_id)
        if trace is None or not any(span.id == span_id for span in trace.spans):
            self.canvas.select_span(None)
            return
        if self.active_trace_id != trace_id:
            with QSignalBlocker(self.jobs):
                self.jobs.setCurrentIndex(self.jobs.findData(trace_id))
            self._load_trace(trace)
        hidden = self.canvas.max_depth is not None and not any(
            event.span.id == span_id for lane in self.canvas.visible_lanes for event in lane.events)
        if hidden:
            self.levels.setCurrentIndex(0)
        self.canvas.select_span(span_id, reveal=hidden or reveal)
