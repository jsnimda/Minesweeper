"""Interactive host execution timeline for retained recognition jobs."""
from math import ceil

from PySide6.QtCore import QPointF, QRectF, QSignalBlocker, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QAbstractScrollArea, QComboBox, QHBoxLayout, QLabel,
                               QSizePolicy, QToolButton, QToolTip, QVBoxLayout, QWidget)

from .timeline_layout import TimelineRange, event_at, layout_trace, ruler_ticks


_HOST_NOTE = ('Measured host wall-clock intervals only. Nested spans are inclusive; overlapping host '
              'calls do not establish GPU kernel overlap. Untimestamped durations and derived remainders '
              'appear only in the performance tree.')


class TimelineCanvas(QAbstractScrollArea):
    """Paint a fixed ruler/labels and scroll measured bars in logical Qt pixels."""
    span_clicked = Signal(int)
    view_changed = Signal()
    HEADER = 26
    ROW = 24
    PAN_STEPS = 1_000_000

    def __init__(self):
        super().__init__()
        self.trace = None
        self.preview = False
        self.historical = False
        self.lanes = self.visible_lanes = ()
        self.max_depth = None
        self.selected_span_id = None
        self.time_range = TimelineRange.fit(0.)
        self._syncing_scrollbars = False
        self.setMinimumHeight(20)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self.horizontalScrollBar().valueChanged.connect(self._pan_changed)
        self.verticalScrollBar().setSingleStep(self.ROW)

    def set_trace(self, trace):
        QToolTip.hideText()
        self.trace = trace
        self.lanes = layout_trace(trace, group_by_category=self.preview) if trace is not None else ()
        self.visible_lanes = self.lanes
        self.max_depth = None
        self.selected_span_id = None
        self.time_range = TimelineRange.fit(trace.root.duration_ms if trace is not None else 0.)
        self.verticalScrollBar().setValue(0)
        self._sync_scrollbars()
        self.viewport().update()
        self.view_changed.emit()

    def set_max_depth(self, depth):
        self.max_depth = depth
        self.visible_lanes = tuple(lane for lane in self.lanes if depth is None or lane.depth <= depth)
        self._sync_scrollbars()
        self.viewport().update()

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
            horizontal.setValue(round(self.PAN_STEPS * view.start_ms / view.extent_ms))
            vertical = self.verticalScrollBar()
            height = max(1, self.viewport().height() - self.HEADER)
            vertical.setPageStep(height)
            vertical.setRange(0, max(0, len(self.visible_lanes) * self.ROW - height))
        finally:
            self._syncing_scrollbars = False

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._sync_scrollbars()

    def scrollContentsBy(self, dx, dy):
        # The ruler and left label column stay fixed rather than scrolling pixels.
        self.viewport().update()

    def _pan_changed(self, value):
        if self._syncing_scrollbars:
            return
        self.time_range = self.time_range.pan_to(value * self.time_range.extent_ms / self.PAN_STEPS)
        self.viewport().update()

    def _set_range(self, view):
        if view == self.time_range:
            return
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

    def _axis(self):
        width = self.viewport().width()
        left = min(158, max(56, width // 3))
        return left, max(left + 1, width - 8)

    def _x(self, time_ms):
        left, right = self._axis()
        return left + (time_ms - self.time_range.start_ms) * (right - left) / self.time_range.width_ms

    def _hit(self, point):
        left, right = self._axis()
        if not left <= point.x() <= right or point.y() < self.HEADER:
            return None
        row = int((point.y() - self.HEADER + self.verticalScrollBar().value()) // self.ROW)
        if not 0 <= row < len(self.visible_lanes):
            return None
        view = self.time_range
        time = view.start_ms + (point.x() - left) * view.width_ms / (right - left)
        value = event_at(self.visible_lanes[row], time, 3 * view.width_ms / (right - left))
        if value is not None and value.start_ms <= view.end_ms and value.end_ms >= view.start_ms:
            return value
        return None

    def _color(self, event):
        if self.preview:
            statuses = {'rejected': '#d17a18', 'failed': '#b54d4d', 'cancelled': '#9354aa'}
            categories = {'Execution': '#64748b', 'Iteration': '#7b8794', 'Click': '#ad628c',
                          'Capture': '#378b9b', 'Recognition': '#497bb3', 'Validation': '#8b8440', 'Solver': '#4d9268'}
            return QColor(statuses.get(event.span.status, categories.get(event.span.category, '#64748b')))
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
            lane_label = f'{lane.category} · level {lane.depth}' if self.preview else lane.label
            label = font.elidedText(lane_label, Qt.TextElideMode.ElideRight, max(0, left - 10))
            painter.drawText(QRectF(5, y, left - 10, self.ROW), Qt.AlignmentFlag.AlignVCenter, label)
        ticks = ruler_ticks(view, max(2, int((right - left) / 76)))
        grid_pen = QColor(palette.mid().color()); grid_pen.setAlpha(85)
        painter.setPen(grid_pen)
        for time, _ in ticks:
            x = self._x(time)
            painter.drawLine(QPointF(x, self.HEADER), QPointF(x, height))
        painter.setClipRect(QRectF(left, self.HEADER, right - left, max(0, height - self.HEADER)),
                            Qt.ClipOperation.IntersectClip)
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
        painter.restore()
        painter.fillRect(QRectF(0, 0, width, self.HEADER), palette.window())
        painter.setPen(palette.text().color())
        painter.drawText(QRectF(5, 0, left - 10, self.HEADER), Qt.AlignmentFlag.AlignVCenter,
                         font.elidedText('Category / depth' if self.preview else 'Host thread / depth', Qt.TextElideMode.ElideRight, left - 10))
        painter.save()
        painter.setClipRect(QRectF(left, 0, right - left, self.HEADER))
        for time, label in ticks:
            x = self._x(time)
            label_width = min(70, right - left)
            label_x = min(max(left, x - label_width / 2), right - label_width)
            painter.drawText(QRectF(label_x, 0, label_width, self.HEADER - 6),
                             Qt.AlignmentFlag.AlignCenter, label + ' ms')
            painter.drawLine(QPointF(x, self.HEADER - 5), QPointF(x, self.HEADER))
        painter.restore()
        painter.setPen(palette.mid().color())
        painter.drawLine(QPointF(left, 0), QPointF(left, height))
        painter.drawLine(QPointF(0, self.HEADER), QPointF(width, self.HEADER))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            value = self._hit(event.position())
            if value is not None:
                self.span_clicked.emit(value.span.id)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        value = self._hit(event.position())
        if value is None:
            point = event.position()
            row = int((point.y() - self.HEADER + self.verticalScrollBar().value()) // self.ROW)
            if point.x() < self._axis()[0] and point.y() >= self.HEADER and 0 <= row < len(self.visible_lanes):
                lane = self.visible_lanes[row]
                label = (f'PREVIEW · {lane.category} · level {lane.depth}' if self.preview else
                         f'{lane.label}\nThread ID: {lane.thread_id}')
                QToolTip.showText(event.globalPosition().toPoint(), label, self.viewport())
            else:
                QToolTip.hideText()
        else:
            span = value.span
            if self.preview:
                lines = [f'PREVIEW · {span.name}', f'Elapsed in scope: {value.start_ms:.3f} – {value.end_ms:.3f} ms',
                         f'Duration: {span.duration_ms:.3f} ms', f'Category: {span.category}',
                         f'Illustrative thread: {span.thread_name} ({span.thread_id})', f'Outcome: {span.status}']
            else:
                origin = 'axis origin' if self.historical else 'job start'
                duration = 'Duration' if self.historical else 'Wall time'
                lines = [span.name, f'{value.start_ms:.6f} – {value.end_ms:.6f} ms from {origin}',
                         f'{duration}: {span.duration_ms:.6f} ms', f'Thread: {span.thread_name} ({span.thread_id})',
                         f'Status: {span.status}']
            for label, metadata in (('Inputs', span.inputs), ('Forward calls', span.passes),
                                    ('Logical inputs', span.logical_inputs), ('Padded inputs', span.padded_inputs),
                                    ('Batch policy', span.batch_policy), ('Bucket', span.bucket_size),
                                    ('Device', span.device), ('Error', span.error_type)):
                if metadata is not None:
                    lines.append(f'{label}: {metadata}')
            QToolTip.showText(event.globalPosition().toPoint(), '\n'.join(lines), self.viewport())
        super().mouseMoveEvent(event)

    def leaveEvent(self, event):
        QToolTip.hideText()
        super().leaveEvent(event)

    def wheelEvent(self, event):
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier and self.trace is not None:
            left, right = self._axis()
            delta = event.angleDelta().y()
            if delta:
                self.zoom(1.25 ** (delta / 120), (event.position().x() - left) / (right - left))
                event.accept()
                return
        super().wheelEvent(event)


class TimelinePanel(QWidget):
    """Choose one retained trace; publish explicit user selections to the explorer."""
    span_selected = Signal(str, int)

    def __init__(self):
        super().__init__()
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        layout = QVBoxLayout(self); layout.setContentsMargins(4, 2, 4, 2); layout.setSpacing(2)
        controls = QHBoxLayout(); controls.setSpacing(4); layout.addLayout(controls)
        self.jobs = QComboBox()
        self.jobs.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.jobs.setMinimumContentsLength(15)
        self.jobs.setToolTip('Each retained job has its own time origin. Jobs are not concatenated.')
        self.jobs.addItem('No recorded jobs'); self.jobs.setEnabled(False)
        controls.addWidget(self.jobs, 1)
        self.levels = QComboBox(); self.levels.setToolTip('Show hierarchy levels of each host thread.')
        controls.addWidget(self.levels)
        self.zoom_out = QToolButton(); self.zoom_out.setText('−'); self.zoom_out.setToolTip('Zoom out')
        self.zoom_in = QToolButton(); self.zoom_in.setText('+'); self.zoom_in.setToolTip('Zoom in (or Ctrl+wheel)')
        self.fit_button = QToolButton(); self.fit_button.setText('Fit'); self.fit_button.setToolTip('Fit the complete job')
        self.zoom_label = QLabel('1×'); self.zoom_label.setToolTip('Horizontal time zoom; drag the scrollbar to pan.')
        for control in (self.zoom_out, self.zoom_label, self.zoom_in, self.fit_button):
            controls.addWidget(control)
        self.note = QLabel('Host, not GPU'); self.note.setToolTip(_HOST_NOTE); controls.addWidget(self.note)
        self.canvas = TimelineCanvas(); self.canvas.setToolTip(_HOST_NOTE); layout.addWidget(self.canvas, 1)
        self._traces = ()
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

    def set_traces(self, traces):
        traces = tuple(traces)
        if traces == self._traces:
            return
        old_trace = self.canvas.trace
        self._traces = traces
        self._by_id = {trace.id: trace for trace in traces}
        active = self._by_id.get(self.active_trace_id, traces[-1] if traces else None)
        with QSignalBlocker(self.jobs):
            self.jobs.clear()
            for index, trace in enumerate(traces, 1):
                suffix = '' if trace.root.status == 'bounds' else f' · {trace.root.duration_ms:.3f} ms'
                self.jobs.addItem(f'{index}. {trace.root.name}{suffix}', trace.id)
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

    def _view_changed(self):
        view = self.canvas.time_range
        active = self.canvas.trace is not None
        self.zoom_label.setText(f'{view.zoom_factor:.3g}×')
        self.zoom_out.setEnabled(active and view.zoom_factor > 1.)
        self.zoom_in.setEnabled(active and view.width_ms > max(1e-6, view.extent_ms / 100_000))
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
