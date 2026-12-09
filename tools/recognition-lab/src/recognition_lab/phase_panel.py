"""Qt presentation of phase diagnostics, with no model or worker dependency."""
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QTextEdit, QToolTip, QVBoxLayout, QWidget)

from .phase_inspection import (available_scopes, build_diagnostic, lattice_preview,
                               observation_series, stored_frequency)


class PhasePlot(QWidget):
    """Resizable numerical plot with sample values available on mouse hover."""
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setMouseTracking(True)
        self.set_data('', '', ())

    def set_data(self, title, unit, series, markers=(), bounds=None):
        self.title, self.unit = title, unit
        self.series, self.markers = tuple(series), tuple(markers)
        self.bounds = bounds
        self._mapping = None
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        palette = self.palette()
        painter.fillRect(self.rect(), palette.base())
        painter.setPen(palette.text().color())
        painter.drawText(8, 16, self.title)
        valid = [(name, np.asarray(x), np.asarray(y), color) for name, x, y, color in self.series if len(x)]
        self._mapping = None
        if not valid or self.width() < 150:
            painter.drawText(8, 40, 'No samples available')
            return
        left, top, right, bottom = 67., 44., self.width()-18., self.height()-34.
        x0 = min(float(x.min()) for _, x, _, _ in valid)
        x1 = max(float(x.max()) for _, x, _, _ in valid)
        if x0 == x1: x0, x1 = x0-.5, x1+.5
        y0, y1 = self.bounds or (min(0., *(float(y.min()) for _, _, y, _ in valid)),
                                  max(0., *(float(y.max()) for _, _, y, _ in valid)))
        if y0 == y1: y1 = y0 + 1.
        px = lambda x: left + (x-x0)/(x1-x0)*(right-left)
        py = lambda y: bottom - (y-y0)/(y1-y0)*(bottom-top)
        self._mapping = (left, right, x0, x1)
        for fraction in (0., .25, .5, .75, 1.):
            x, y = x0+(x1-x0)*fraction, y0+(y1-y0)*fraction
            painter.setPen(palette.mid().color())
            painter.drawLine(QPointF(px(x), top), QPointF(px(x), bottom))
            painter.drawLine(QPointF(left, py(y)), QPointF(right, py(y)))
            painter.setPen(palette.text().color())
            painter.drawText(QRectF(px(x)-34, bottom+2, 68, 16), Qt.AlignmentFlag.AlignHCenter, f'{x:.4g}')
            painter.drawText(QRectF(1, py(y)-8, left-6, 16), Qt.AlignmentFlag.AlignRight, f'{y:.4g}')
        painter.drawText(QRectF(left, bottom+17, right-left, 16), Qt.AlignmentFlag.AlignHCenter, self.unit)
        painter.save()
        painter.setClipRect(QRectF(left, top, right-left, bottom-top))
        for _, x, y, color in valid:
            path = QPainterPath(QPointF(px(x[0]), py(y[0])))
            for a, b in zip(x[1:], y[1:]): path.lineTo(QPointF(px(a), py(b)))
            painter.setPen(QPen(QColor(color), 1.4))
            if len(x) == 1: painter.drawEllipse(QPointF(px(x[0]), py(y[0])), 2, 2)
            else: painter.drawPath(path)
        for _, positions, color, dashed in self.markers:
            pen = QPen(QColor(color), 1.3)
            if dashed: pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            for position in positions:
                if x0 <= position <= x1:
                    painter.drawLine(QPointF(px(position), top), QPointF(px(position), bottom))
        painter.restore()
        # Marker and series names are also exposed in the panel's textual legend.
        painter.setPen(palette.text().color())
        painter.drawText(8, 33, ' · '.join(name for name, *_ in valid))

    def mouseMoveEvent(self, event):
        if self._mapping is None: return
        left, right, x0, x1 = self._mapping
        mouse_x = event.position().x()
        if not left <= mouse_x <= right:
            QToolTip.hideText(); return
        coordinate = x0 + (mouse_x-left)/(right-left)*(x1-x0)
        lines = []
        for name, x, y, _ in self.series:
            if len(x) and x[0] <= coordinate <= x[-1]:
                index = int(np.argmin(np.abs(x-coordinate)))
                lines.append(f'{name}: {x[index]:.6g} {self.unit}; value {y[index]:.7g}')
        if lines:
            QToolTip.showText(event.globalPosition().toPoint(), '\n'.join(lines), self)
        else: QToolTip.hideText()


class PhasePanel(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapshot = self.identity = self.data = None
        layout = QVBoxLayout(self)
        controls = QHBoxLayout(); layout.addLayout(controls)
        self.scope = QComboBox(); controls.addWidget(self.scope)
        self.inspect = QPushButton('Inspect phase'); controls.addWidget(self.inspect)
        self.axis = QComboBox(); self.axis.addItems(['X axis', 'Y axis']); controls.addWidget(self.axis)
        self.observation = QComboBox(); controls.addWidget(self.observation, 1)
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); layout.addWidget(scroll, 1)
        content = QWidget(); scroll.setWidget(content); body = QVBoxLayout(content)
        self.phase = PhasePlot(); self.support = PhasePlot(); self.spectrum = PhasePlot()
        for plot in (self.phase, self.support, self.spectrum): body.addWidget(plot)
        self.legend = QLabel(); self.legend.setWordWrap(True); body.addWidget(self.legend)
        self.details = QTextEdit(); self.details.setReadOnly(True); self.details.setMinimumHeight(190)
        body.addWidget(self.details)
        self.preview_label = QLabel('Periodic lattice preview (not board extent; includes padding)')
        self.preview = QLabel(); body.addWidget(self.preview_label); body.addWidget(self.preview)
        self.inspect.clicked.connect(self.calculate)
        self.scope.currentTextChanged.connect(self.clear)
        self.axis.currentIndexChanged.connect(self.refresh)
        self.observation.currentIndexChanged.connect(self.refresh)
        self.set_context(None, None)

    def set_context(self, snapshot, identity):
        if self.snapshot is snapshot and self.identity == identity and self.scope.count(): return
        self.snapshot, self.identity = snapshot, identity
        scopes = available_scopes(snapshot, identity)
        self.scope.blockSignals(True); self.scope.clear(); self.scope.addItems(scopes); self.scope.blockSignals(False)
        self.inspect.setEnabled(bool(scopes)); self.scope.setEnabled(bool(scopes))
        self.clear()

    def clear(self, *_):
        self.data = None
        self.observation.blockSignals(True); self.observation.clear(); self.observation.blockSignals(False)
        self.status.setText('Click Inspect phase to analyze retained compact evidence (CPU only).' if self.scope.count()
                            else 'Select a predicted trial, observation or geometry with combined phase evidence.')
        self.refresh()

    def calculate(self):
        self.clear()
        try:
            self.data = build_diagnostic(self.snapshot, self.identity, self.scope.currentText())
        except (ValueError, ArithmeticError) as exc:
            self.status.setText(f'Phase inspection unavailable: {exc}'); return
        self.observation.blockSignals(True)
        self.observation.addItem('Combined only', None)
        for index in range(len(self.data.observations)):
            self.observation.addItem(f'Compare observation {index}', index)
        self.observation.blockSignals(False)
        self.status.setText(f'{self.data.title} · {self.data.scope} · Original compact evidence; FFT candidates recomputed on CPU')
        self.refresh()

    def refresh(self, *_):
        data = self.data
        self.axis.setEnabled(data is not None)
        self.observation.setEnabled(data is not None and bool(data.observations))
        self.preview.clear(); self.preview_label.hide(); self.preview.hide()
        if data is None:
            for plot, title in ((self.phase, 'Complex phase'), (self.support, 'Weighted support'), (self.spectrum, 'Weighted FFT magnitude')):
                plot.set_data(title, '', ())
            self.details.clear(); self.legend.clear(); return
        axis = self.axis.currentIndex(); d = data.axes[axis]
        phase = [('Real', d.positions, d.signal.real, '#3987dc'), ('Imaginary', d.positions, d.signal.imag, '#b778dc')]
        support = [('Support', d.positions, d.support, '#39ad79')]
        compare = self.observation.currentData()
        if compare is not None:
            positions, signal, weights = observation_series(data, compare, axis)
            phase.extend([('Obs real', positions, signal.real, '#e49a43'), ('Obs imaginary', positions, signal.imag, '#d96182')])
            support.append(('Obs native support', positions, weights, '#e49a43'))
        self.phase.set_data('Complex phase', d.space, phase, bounds=(-1.5, 1.5))
        self.support.set_data('Weighted support (not a probability)', d.space, support)
        stored = stored_frequency(data, axis)
        refined = [1/c.pitch for c in d.candidates]
        markers = [('FFT proposal', d.proposals, '#e49a43', True), ('Refined', refined, '#3987dc', False)]
        if data.diagnostic_pair is not None:
            markers.append(('Recomputed selected', [1/data.diagnostic_pair[axis].pitch], '#b778dc', True))
        if stored is not None: markers.append(('Stored lattice', [stored], '#39ad79', False))
        self.spectrum.set_data('Weighted FFT magnitude · allowed pitch range', 'cycles / working raster px',
                               [('FFT magnitude', d.frequencies, d.spectrum, '#999999')], markers)
        self.legend.setText('Phase: blue real, purple imaginary; comparison: orange real/support, pink imaginary. '
                            'FFT markers: orange dashed proposal, blue refined, purple dashed recomputed joint choice, green stored lattice. '
                            'Global spatial axes use screenshot pixels; FFT and candidate pitch use the first observation raster. '
                            'Comparison support uses the observation’s native orthogonal pixel units, not the combined raster. '
                            'Hover plots for sample values.')
        lines = [f'Stored fit: {data.method}', f'Stored reasons: {", ".join(data.reasons) or "none"}',
                 f'Working raster scale: {d.scale:.7g} input px / screenshot px',
                 f'Stored frequency: {stored:.8g}' if stored is not None else 'Stored lattice unavailable']
        if data.stored_lattice is not None:
            l = data.stored_lattice
            lines.append(f'Stored source pitch: {l.pitch_x:.6g}, {l.pitch_y:.6g}; origin: {l.origin_x:.6g}, {l.origin_y:.6g}')
        lines.append(f'Recomputed joint fit: {data.pair_reason or "resolved"}')
        if data.diagnostic_pair is not None:
            c = data.diagnostic_pair[axis]; lines.append(f'Recomputed selected pitch: {c.pitch:.7g} raster px')
        lines.append('\nFFT candidates (recomputed; eligibility uses recognition thresholds):')
        for i, c in enumerate(d.candidates):
            proposal = d.proposals[i]
            lines.append(f'{i}: bin {proposal:.7g} → {1/c.pitch:.7g}; pitch {c.pitch:.6g}; '
                         f'origin mod pitch {c.origin_mod_pitch:.6g}; magnitude {c.magnitude:.5f}; '
                         f'coherence {c.coherence:.5f}; {"eligible" if c in d.eligible else "filtered"}')
        if not d.candidates: lines.append('No candidates')
        if data.observations:
            lines.append('\nStored observation checks (unresolved results may refer to a rejected fit):')
            for i in range(len(data.observations)):
                check = data.checks[i][axis] if i < len(data.checks) else None
                lines.append(f'Obs {i}: ' + ('no stored informative check' if check is None else
                    f'magnitude {check.magnitude:.5f}; coherence {check.coherence:.5f}; '
                    f'residual {check.residual:.5f} screenshot px; {"agrees" if check.agrees else "disagrees"}'))
        self.details.setPlainText('\n'.join(lines))
        image = lattice_preview(data)
        if image is not None:
            image = image.convert('RGB'); width, height = image.size
            qimage = QImage(image.tobytes(), width, height, width*3, QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(QPixmap.fromImage(qimage).scaled(320, 320, Qt.AspectRatioMode.KeepAspectRatio))
            self.preview_label.setText('Stored lattice preview (periodic lines, not extent; includes padding)' if data.stored_lattice else 'Original input · no stored lattice')
            self.preview_label.show(); self.preview.show()
