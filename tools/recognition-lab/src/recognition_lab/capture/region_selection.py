"""Interactive selection in a single monitor's logical coordinate space."""
from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QDialog
from PySide6.QtGui import QGuiApplication


def screen_for_monitor(backend, monitor):
    screens = QGuiApplication.screens()
    if backend == 'Qt':
        matches = [screen for screen in screens if screen is monitor]
    else:
        bounds = (monitor['left'], monitor['top'], monitor['width'], monitor['height'])
        matches = [screen for screen in screens if (screen.geometry().x(), screen.geometry().y(),
                   screen.geometry().width(), screen.geometry().height()) == bounds]
    if (len(matches) != 1 or sum(screen.geometry() == matches[0].geometry()
                                 for screen in screens) != 1):
        raise ValueError('Selected monitor does not have a unique Qt screen coordinate mapping')
    return matches[0]


class RegionSelection(QDialog):
    def __init__(self, screen):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.setGeometry(screen.geometry())
        self.start = None
        self.end = None
        self.region = None

    def _point(self, event):
        point = event.position().toPoint()
        return QPoint(max(0, min(self.width(), point.x())), max(0, min(self.height(), point.y())))

    def _rectangle(self):
        if self.start is None or self.end is None:
            return None
        x, y = min(self.start.x(), self.end.x()), min(self.start.y(), self.end.y())
        return (x, y, abs(self.end.x() - self.start.x()), abs(self.end.y() - self.start.y()))

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.start = self.end = self._point(event)
            self.update()

    def mouseMoveEvent(self, event):
        if self.start is not None:
            self.end = self._point(event)
            self.update()

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.start is not None:
            self.end = self._point(event)
            rect = self._rectangle()
            if rect[2] and rect[3]:
                self.region = rect
                self.accept()
            else:
                self.start = self.end = None
                self.update()

    def keyPressEvent(self, event):
        if event.key() == Qt.Key.Key_Escape:
            self.reject()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 100))
        rect = self._rectangle()
        if rect and rect[2] and rect[3]:
            box = QRect(*rect)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            painter.fillRect(box, Qt.GlobalColor.transparent)
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)
            painter.setPen(QPen(Qt.GlobalColor.white, 2))
            painter.drawRect(box.adjusted(0, 0, -1, -1))
            label = f'{rect[2]} × {rect[3]}'
            painter.drawText(box.adjusted(5, 5, -5, -5), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, label)


def select_region(backend, monitor):
    screen = screen_for_monitor(backend, monitor)
    geometry = QRect(screen.geometry())
    dialog = RegionSelection(screen)
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    if screen_for_monitor(backend, monitor) is not screen or screen.geometry() != geometry:
        raise ValueError('Monitor configuration changed during region selection')
    return dialog.region
