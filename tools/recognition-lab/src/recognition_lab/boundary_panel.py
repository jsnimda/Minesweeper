"""Boundary-search presentation: original chain records and compact projections."""
import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton,
                               QScrollArea, QTextEdit, QVBoxLayout, QWidget)

from .boundary_inspection import (SIDES, CLOSE_EDGE, boundary_context, build_boundary_diagnostic,
                                  describe_boundary, source_overlay)
from .phase_panel import PhasePlot


class BoundaryPanel(QWidget):
    overlay_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.snapshot = self.identity = self.context = self.data = None
        self.active = False
        self.overlay = source_overlay(None, None)
        layout = QVBoxLayout(self)
        controls = QHBoxLayout(); layout.addLayout(controls)
        self.inspect = QPushButton('Inspect boundaries'); controls.addWidget(self.inspect)
        self.side = QComboBox(); self.side.addItems([s.title() for s in SIDES]); controls.addWidget(self.side)
        self.space = QComboBox(); self.space.addItems(['Model-input px', 'Screenshot px']); controls.addWidget(self.space)
        self.show_overlay = QCheckBox('Source overlay'); controls.addWidget(self.show_overlay)
        navigation = QHBoxLayout(); layout.addLayout(navigation)
        self.chain = QComboBox(); navigation.addWidget(self.chain, 2)
        self.attempt = QComboBox(); navigation.addWidget(self.attempt, 1)
        self.status = QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); layout.addWidget(scroll, 1)
        content = QWidget(); scroll.setWidget(content); body = QVBoxLayout(content)
        self.response = PhasePlot(); self.counts = PhasePlot()
        body.addWidget(self.response); body.addWidget(self.counts)
        self.legend = QLabel('Orange dashed: strongest eligible samples; green: stored peak; purple: diagnostic-only peak; gray dashed: movement edge cutoffs. '
                             'Counts: observed and supporting (probability ≥ 0.5); eligibility requires ≥ 2 supporting pixels. '
                             'Source overlay: blue chain canvases, white selected canvas, green stored peak / purple diagnostic peak, '
                             'orange snapped votes, cyan resolved consensus (reference line, not board extent). '
                             'Overlay appears only in Source image mode. Hover plots for exact sample values.')
        self.legend.setWordWrap(True); body.addWidget(self.legend)
        self.details = QTextEdit(); self.details.setReadOnly(True); self.details.setMinimumHeight(260); body.addWidget(self.details)
        self.inspect.clicked.connect(self.calculate)
        self.side.currentIndexChanged.connect(self.populate_chains)
        self.chain.currentIndexChanged.connect(self.populate_attempts)
        self.attempt.currentIndexChanged.connect(self.refresh)
        self.space.currentIndexChanged.connect(self.refresh)
        self.show_overlay.toggled.connect(lambda _: self.overlay_changed.emit())
        self.set_context(None, None)

    def set_context(self, snapshot, identity):
        if self.snapshot is snapshot and self.identity == identity and self.context is not None:
            return
        self.snapshot, self.identity = snapshot, identity
        self.context = boundary_context(snapshot, identity)
        self.active = False; self.data = None; self.overlay = source_overlay(None, None)
        self.inspect.setEnabled(self.context is not None)
        for widget in (self.chain, self.attempt):
            widget.blockSignals(True); widget.clear(); widget.blockSignals(False)
        self.status.setText('Click Inspect boundaries to examine retained evidence (CPU only).'
                            if self.context is not None else 'Select geometry, a trial or an observation with retained evidence.')
        self._clear_plots(); self.details.clear(); self._controls()
        # The main window redraws after changing snapshot/selection. Do not
        # trigger a nested redraw while it is still updating its state.

    def _controls(self):
        for widget in (self.side, self.space, self.chain):
            widget.setEnabled(self.active)
        self.attempt.setEnabled(self.active and self.attempt.count() > 0)
        self.show_overlay.setEnabled(self.active and self.data is not None)

    def _clear_plots(self):
        self.response.set_data('Boundary response sum', '', ())
        self.counts.set_data('Observed and supporting pixels', '', ())

    def calculate(self):
        if self.context is None:
            return
        self.active = True
        self.populate_chains()

    def populate_chains(self, *_):
        if not self.active:
            return
        side = SIDES[self.side.currentIndex()]
        self.chain.blockSignals(True); self.chain.clear()
        if self.context.leaf_kind is not None:
            self.chain.addItem(f'Selected {self.context.leaf_kind} {self.context.leaf_index} · channel only', 'leaf')
        for index, chain in self.context.chains(side):
            self.chain.addItem(f'Chain {index} · initial obs {chain.initial_index} · {chain.status}', index)
        self.chain.blockSignals(False)
        self.populate_attempts()

    def populate_attempts(self, *_):
        if not self.active:
            return
        self.attempt.blockSignals(True); self.attempt.clear()
        side = SIDES[self.side.currentIndex()]
        chain = dict(self.context.chains(side)).get(self.chain.currentData())
        if chain is not None:
            for i, attempt in enumerate(chain.attempts):
                self.attempt.addItem(f'Attempt {i} · obs {attempt.observation_index}', i)
            if self.attempt.count():
                self.attempt.setCurrentIndex(self.attempt.count() - 1)
        self.attempt.blockSignals(False)
        self.refresh()

    def refresh(self, *_):
        if not self.active:
            return
        self.data = None; self.overlay = source_overlay(None, None); self._clear_plots()
        side = SIDES[self.side.currentIndex()]
        choice = self.chain.currentData()
        try:
            if choice == 'leaf':
                self.data = build_boundary_diagnostic(self.context, side)
            elif choice is not None and self.attempt.currentData() is not None:
                self.data = build_boundary_diagnostic(self.context, side, chain_index=choice,
                                                      attempt_index=self.attempt.currentData())
        except (ValueError, ArithmeticError) as exc:
            self.status.setText(f'Boundary channel inspection unavailable: {exc}')
        else:
            self.status.setText('Stored chain/consensus · original projections · CPU extraction comparison only'
                                if self.data is not None else 'No attempt/channel selected; stored side summary below.')
        d = self.data
        if d is not None:
            self.overlay = source_overlay(self.context, d)
            if d.projection is not None:
                source = self.space.currentIndex() == 1
                x = d.source_positions if source else d.positions
                unit = self.space.currentText()
                response, observed, support = d.projection
                markers = [('Strongest eligible samples', x[d.winners], '#e49a43', True)]
                if d.peak is not None:
                    markers.append(('Stored peak' if d.attempt is not None else 'Diagnostic peak',
                                    [d.peak_source if source else d.peak.physical_position],
                                    '#39ad79' if d.attempt is not None else '#b778dc', False))
                # Include the 10% full-canvas edge cutoffs used by movement.
                # They are not candidate eligibility thresholds.
                size = len(x)
                cutoffs = np.array([CLOSE_EDGE*size, (1-CLOSE_EDGE)*size])
                if source:
                    axis = 0 if side in ('left', 'right') else 1
                    points = np.zeros((2, 2)); points[:, axis] = cutoffs
                    cutoffs = d.tile.input_to_screen(points)[:, axis]
                self.response.set_data('Boundary response sum', unit, [('Response', x, response, '#3987dc')],
                                       markers + [('Movement edge cutoffs', cutoffs, '#9299a3', True)])
                self.counts.set_data('Observed and supporting pixels', unit,
                                     [('Observed', x, observed, '#9299a3'), ('Supporting', x, support, '#39ad79'),
                                      ('Minimum support', x, np.full(len(x), 2), '#e49a43')], markers)
        self.details.setPlainText(describe_boundary(self.context, side, d))
        self._controls(); self.overlay_changed.emit()

    def overlay_for(self, snapshot, identity):
        # An old callback must never expose a previous snapshot's overlay.
        if (self.active and self.show_overlay.isChecked() and self.snapshot is snapshot
                and self.identity == identity):
            return self.overlay
        return None
