import skia
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QWidget

from .image_viewer import surface_pixmap
from .rendering import current_numeric_labels, draw


class Overlay(QWidget):
    def __init__(self, main):
        super().__init__(None, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.main = main
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)

    def show_frame(self):
        mapping = self.main.frame.mapping if self.main.frame else None
        if mapping is None:
            raise ValueError('This image has no verified desktop mapping')
        self.setGeometry(round(mapping.origin_x), round(mapping.origin_y), round(mapping.logical_width), round(mapping.logical_height))
        self.setWindowOpacity(self.main.opacity.value())
        self.show(); self.update()

    def paintEvent(self, event):
        mapping = self.main.frame.mapping
        if not mapping or not self.width() or not self.height(): return
        dpr = self.devicePixelRatioF()
        surface = skia.Surface(max(1, round(self.width()*dpr)), max(1, round(self.height()*dpr)))
        canvas = surface.getCanvas(); canvas.clear(skia.ColorTRANSPARENT)
        canvas.scale(dpr*self.width()/mapping.pixel_width, dpr*self.height()/mapping.pixel_height)
        labels = current_numeric_labels(self.main.recognition, self.main.frame.image, self.main.pipeline)
        draw(canvas, self.main.result, self.main.overlay_layers(), numeric_labels=labels,
             image_size=self.main.frame.image.size)
        pixmap = surface_pixmap(surface); pixmap.setDevicePixelRatio(dpr)
        painter = QPainter(self); painter.drawPixmap(0, 0, pixmap)
