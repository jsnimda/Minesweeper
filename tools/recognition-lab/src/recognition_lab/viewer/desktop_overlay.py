"""Click-through desktop rendering from a fresh, verified frame mapping."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass

import skia
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from ..recognition.results import DesktopMapping, RecognitionResult
from .image_viewer import surface_pixmap
from .rendering import draw


@dataclass(frozen=True)
class OverlayState:
    mapping: DesktopMapping | None
    result: RecognitionResult | None
    layers: Mapping[str, bool]
    numeric_labels: tuple[tuple[int, str], ...]
    image_size: tuple[int, int]
    opacity: float


class Overlay(QWidget):
    def __init__(self, state: Callable[[], OverlayState | None]):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
                         | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput
                         | Qt.WindowType.WindowDoesNotAcceptFocus)
        self._state = state
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def show_frame(self):
        state = self._state()
        if state is None or state.mapping is None:
            raise ValueError('This image has no verified desktop mapping')
        mapping = state.mapping
        self.setGeometry(round(mapping.origin_x), round(mapping.origin_y),
                         round(mapping.logical_width), round(mapping.logical_height))
        self.setWindowOpacity(state.opacity)
        self.show()
        self.update()

    def paintEvent(self, event):
        state = self._state()
        if state is None or state.mapping is None or not self.width() or not self.height():
            return
        mapping = state.mapping
        dpr = self.devicePixelRatioF()
        surface = skia.Surface(max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr)))
        canvas = surface.getCanvas()
        canvas.clear(skia.ColorTRANSPARENT)
        canvas.scale(dpr * self.width() / mapping.pixel_width, dpr * self.height() / mapping.pixel_height)
        draw(canvas, state.result, state.layers, numeric_labels=state.numeric_labels, image_size=state.image_size)
        pixmap = surface_pixmap(surface)
        pixmap.setDevicePixelRatio(dpr)
        painter = QPainter(self)
        painter.drawPixmap(0, 0, pixmap)
