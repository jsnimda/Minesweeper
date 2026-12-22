"""Read-only selected-cell inspector using retained model evidence."""
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QFormLayout, QHBoxLayout, QLabel, QProgressBar, QScrollArea,
                               QVBoxLayout, QWidget)
import numpy as np

from .cell_inspection import cell_details


class CellInspector(QWidget):
    def __init__(self):
        super().__init__()
        self._result = None
        self._selected = None
        self._initialized = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True); layout.addWidget(scroll)
        body = QWidget(); self.content = QVBoxLayout(body); self.content.setContentsMargins(4, 4, 4, 4); scroll.setWidget(body)
        self.summary = QLabel(); self.summary.setWordWrap(True)
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content.addWidget(self.summary)
        self.solver_title = QLabel('Solver')
        self.solver_summary = QLabel()
        self.solver_summary.setWordWrap(True)
        self.solver_summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.content.addWidget(self.solver_title)
        self.content.addWidget(self.solver_summary)
        self.preview_title = QLabel()
        self.preview = QLabel(); self.preview.setFixedSize(128, 128)
        self.content.addWidget(self.preview_title)
        self.content.addWidget(self.preview, 0, Qt.AlignmentFlag.AlignLeft)
        self.predictions = QWidget(); self.prediction_layout = QVBoxLayout(self.predictions)
        self.prediction_layout.setContentsMargins(0, 0, 0, 0)
        self.content.addWidget(self.predictions)
        self.content.addStretch()
        self.set_selection(None, None)

    def set_selection(self, result, selected):
        if self._initialized and self._result is result and self._selected == selected:
            return
        self._initialized = True
        self._result, self._selected = result, selected
        self.set_details(cell_details(result.board, selected) if result is not None else None,
                         recognition_available=result is not None)

    def set_details(self, detail, *, recognition_available=True, provenance=None):
        historical = provenance is not None
        if historical:
            self._initialized = False
        while self.prediction_layout.count():
            item = self.prediction_layout.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.preview_title.setVisible(detail is not None)
        self.preview.setVisible(detail is not None and detail.patch is not None)
        self.preview.clear()
        if not recognition_available:
            self.summary.setText('No cell recognition result available.')
            return
        if detail is None:
            self.summary.setText('Recognition available; select a cell to inspect it.')
            return
        rect = ', '.join(repr(value) for value in detail.rectangle)
        bounds_label = 'Fitted cell bounds' if historical else 'Source rectangle'
        text = (f'Row {detail.row}, column {detail.column} (zero-based)\n'
                f'{bounds_label} (left, top, right, bottom): ({rect})\n'
                f'Extraction: {"valid" if detail.valid else "invalid"}')
        if not detail.valid:
            text += '\nPrediction and probabilities are not meaningful for an invalid extraction slot.'
        else:
            text += f'\nPredicted visible state: {detail.prediction}\nMaximum canonical probability: {detail.confidence:.9g}'
        if historical:
            text = f'Historical · read-only\n{provenance}\n{text}\nModel input and extraction rectangle were not retained.'
            if detail.valid and (detail.surface is None or detail.content is None):
                text += '\nFactorized-head evidence is incomplete or was not retained.'
            if detail.valid:
                text += '\nInvalid probability mass was not retained.'
        self.summary.setText(text)
        if detail.patch is None:
            self.preview_title.setText('Source image crop unavailable')
        else:
            patch = np.ascontiguousarray(detail.patch)
            height, width = patch.shape[:2]
            label = 'Source image crop' if historical else 'Extracted model input'
            self.preview_title.setText(f'{label} ({width} × {height} RGB)')
            image = QImage(patch.data, width, height, patch.strides[0], QImage.Format.Format_RGB888).copy()
            self.preview.setPixmap(QPixmap.fromImage(image).scaled(128, 128, Qt.AspectRatioMode.KeepAspectRatio,
                                                                   Qt.TransformationMode.FastTransformation))
        if not detail.valid:
            return
        conditional = detail.surface is not None or detail.content is not None or detail.invalid_mass is not None
        title = ('Conditional canonical visible probabilities' if conditional else 'Canonical visible probabilities')
        self._add_probabilities(title + ' (model probabilities; not calibrated reliability)', detail.visible)
        if detail.surface is not None or detail.content is not None or detail.invalid_mass is not None:
            note = QLabel('Factorized-head probabilities are separate from canonical visible probabilities. '
                          'Invalid mass is the probability of incompatible surface/content combinations before '
                          'conditioning on valid visible states.')
            note.setWordWrap(True); self.prediction_layout.addWidget(note)
            if detail.invalid_mass is not None:
                self.prediction_layout.addWidget(QLabel(f'Invalid probability mass: {detail.invalid_mass:.9g}'))
            if detail.surface is not None:
                self._add_probabilities('Surface head probabilities', detail.surface)
            if detail.content is not None:
                self._add_probabilities('Content head probabilities', detail.content)

    def set_solver_details(self, details):
        from .solver_inspection import format_solver_cell_details
        self.solver_summary.setText(format_solver_cell_details(details))

    def _add_probabilities(self, title, rows):
        section = QWidget(); form = QFormLayout(section)
        label = QLabel(title); label.setWordWrap(True); form.addRow(label)
        for name, probability in rows:
            row = QWidget(); layout = QHBoxLayout(row); layout.setContentsMargins(0, 0, 0, 0)
            value = QLabel(f'{probability:.9g}'); value.setMinimumWidth(75)
            bar = QProgressBar(); bar.setRange(0, 10000); bar.setValue(round(max(0., min(1., probability)) * 10000))
            bar.setTextVisible(False)
            layout.addWidget(value); layout.addWidget(bar, 1)
            form.addRow(name, row)
        self.prediction_layout.addWidget(section)
