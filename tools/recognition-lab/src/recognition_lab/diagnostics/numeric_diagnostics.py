"""Read-only CTC frame diagnostics from stored numeric inference output."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from numeric_recognition.labels import CHARACTERS, CTC_BLANK_INDEX, NUM_CLASSES
from PySide6.QtCore import QEvent, QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QLabel, QScrollArea, QSizePolicy, QToolTip, QVBoxLayout, QWidget

from ..inspection.numeric_inspection import rgb_qimage

if TYPE_CHECKING:
    import torch


@dataclass(frozen=True)
class FrameDiagnostics:
    image: object
    probabilities: torch.Tensor
    path: tuple[int, ...]
    tokens: tuple[str, ...]
    text: str


def frame_diagnostics(inference):
    """Softmax over classes; frame values are not sequence confidence."""
    import torch

    logits = inference.frame_logits.detach().to(device='cpu', dtype=torch.float32)
    width, height = inference.input_size
    if (inference.input_image.size != (width, height) or logits.ndim != 2
            or logits.shape != (width, NUM_CLASSES) or len(inference.frame_path) != width):
        raise ValueError('Stored CTC frames do not match the model input dimensions')
    path = tuple(inference.frame_path)
    if any(type(index) is not int or not 0 <= index < NUM_CLASSES for index in path):
        raise ValueError('Invalid stored CTC frame path')
    tokens = list(CHARACTERS)
    tokens.insert(CTC_BLANK_INDEX, 'blank')
    return FrameDiagnostics(inference.input_image, torch.softmax(logits, dim=-1), path, tuple(tokens), inference.text)


class FrameCanvas(QWidget):
    """One source pixel and one CTC frame per column, enlarged with no smoothing."""
    LEFT, COLUMN, ROW, IMAGE_HEIGHT = 72, 36, 19, 64

    def __init__(self):
        super().__init__()
        self.data = None
        self.image = None
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.resize(1, 1)

    def set_data(self, data):
        self.data = data
        self.image = rgb_qimage(data.image) if data is not None else None
        width = self.LEFT + self.COLUMN * len(data.path) if data is not None else 1
        height = self.IMAGE_HEIGHT + self.ROW * (len(data.tokens) + 3) if data is not None else 1
        self.setFixedSize(width, height)
        self.update()

    def frame_rect(self, index, top=0, height=None):
        return QRectF(self.LEFT + index * self.COLUMN, top, self.COLUMN,
                      self.IMAGE_HEIGHT if height is None else height)

    def event(self, event):
        if event.type() == QEvent.Type.ToolTip and self.data is not None:
            index = (event.pos().x() - self.LEFT) // self.COLUMN
            if 0 <= index < len(self.data.path):
                values = self.data.probabilities[index]
                lines = [f'Frame / input column {index}',
                         f'Greedy token: {self.data.tokens[self.data.path[index]]}']
                lines += [f'{token}: {float(values[row]):.8g}' for row, token in enumerate(self.data.tokens)]
                QToolTip.showText(event.globalPos(), '\n'.join(lines), self)
                return True
        return super().event(event)

    def paintEvent(self, event):
        if self.data is None:
            return
        data = self.data
        painter = QPainter(self)
        painter.fillRect(event.rect(), self.palette().base())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(QRectF(self.LEFT, 0, self.COLUMN * len(data.path), self.IMAGE_HEIGHT), self.image)
        painter.setPen(self.palette().text().color())
        painter.drawText(QRectF(0, 0, self.LEFT - 4, self.IMAGE_HEIGHT), Qt.AlignmentFlag.AlignVCenter, 'Input')
        painter.drawText(QRectF(0, self.IMAGE_HEIGHT, self.LEFT - 4, self.ROW), Qt.AlignmentFlag.AlignVCenter, 'Token')
        painter.drawText(QRectF(0, self.IMAGE_HEIGHT + self.ROW, self.LEFT - 4, self.ROW), Qt.AlignmentFlag.AlignVCenter, 'P(token)')
        start = max(0, (event.rect().left() - self.LEFT) // self.COLUMN)
        end = min(len(data.path), (event.rect().right() - self.LEFT) // self.COLUMN + 1)
        for row, token in enumerate(data.tokens):
            top = self.IMAGE_HEIGHT + (row + 2) * self.ROW
            painter.setPen(self.palette().text().color())
            painter.drawText(QRectF(0, top, self.LEFT - 4, self.ROW), Qt.AlignmentFlag.AlignVCenter, token)
            for index in range(start, end):
                probability = float(data.probabilities[index, row])
                # Black is 0, bright cyan is 1; fixed scale across all frames.
                painter.fillRect(self.frame_rect(index, top, self.ROW), QColor(0, round(220 * probability), round(255 * probability)))
        for index in range(start, end):
            token = data.tokens[data.path[index]]
            probability = float(data.probabilities[index, data.path[index]])
            painter.setPen(self.palette().text().color())
            painter.drawText(self.frame_rect(index, self.IMAGE_HEIGHT, self.ROW), Qt.AlignmentFlag.AlignCenter,
                             '∅' if data.path[index] == CTC_BLANK_INDEX else token)
            painter.drawText(self.frame_rect(index, self.IMAGE_HEIGHT + self.ROW, self.ROW),
                             Qt.AlignmentFlag.AlignCenter, f'{probability:.2f}')


class NumericDiagnostics(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.summary = QLabel('Select a recognized numeric detection.')
        self.summary.setWordWrap(True)
        self.summary.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.summary.setTextFormat(Qt.TextFormat.PlainText)
        layout.addWidget(self.summary)
        self.description = QLabel('Frame probabilities (softmax; not sequence confidence). Black 0 → cyan 1; ∅ = blank. Rows: ' + ', '.join((*CHARACTERS, 'blank')) + '. Scroll for all frames; hover for values.')
        self.description.setWordWrap(True)
        layout.addWidget(self.description)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(False)
        self.scroll.setMinimumSize(0, 0)
        self.canvas = FrameCanvas()
        self.scroll.setWidget(self.canvas)
        layout.addWidget(self.scroll, 1)
        self._result = object()
        self.set_result(None)

    def set_result(self, result):
        if result is self._result:
            return
        self._result = result
        if result is None:
            self.canvas.set_data(None)
            self.summary.setText('Select a recognized numeric detection.')
            self.description.hide(); self.scroll.hide()
            return
        data = frame_diagnostics(result.inference)
        self.canvas.set_data(data)
        self.summary.setText('Decoded transcription: ' + (data.text if data.text else '(empty prediction)'))
        self.description.show(); self.scroll.show()
        self.scroll.horizontalScrollBar().setValue(0)
        self.scroll.verticalScrollBar().setValue(0)
