"""Numeric result properties and bounded previews for the existing inspector."""
from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from .inspector import Property, Section, _section
from ..recognition.results import NumericFailure


def numeric_section(result):
    inference = result.inference
    return numeric_value_section(
        text=inference.text, detection=result.detection, crop_box=result.crop.box,
        clipped=result.crop.clipped, original=inference.original_size, prepared=inference.input_size,
        model_id=result.model_id, checkpoint=result.checkpoint_path,
        fingerprint=result.checkpoint_sha256 or result.fingerprint_status,
        epoch=result.checkpoint_epoch, device=result.execution_device, duration_ms=result.duration_ms,
    )


def numeric_value_section(*, text, detection, crop_box, clipped, original, prepared, model_id,
                          checkpoint=None, fingerprint=None, epoch=None, device=None, duration_ms=None):
    resolution = 'Preserved' if original == prepared else 'Increased' if prepared[1] > original[1] else 'Decreased'
    return _section('Numeric recognition', (
        ('Recognized text', text or '(empty prediction)'),
        ('Detection class', detection.name),
        ('Detection confidence', detection.confidence),
        ('Detection box (screenshot px)', repr(detection.box)),
        ('Crop box (screenshot px)', repr(crop_box)),
        ('Crop clipped to screenshot', clipped),
        ('Original crop size (px)', f'{original[0]} × {original[1]}'),
        ('Model input size (px)', f'{prepared[0]} × {prepared[1]}'),
        ('Preprocessing resolution', resolution),
        ('Numeric checkpoint', checkpoint),
        ('Numeric model load ID', model_id),
        ('Checkpoint SHA-256', fingerprint),
        ('Checkpoint epoch', epoch),
        ('Execution device', device),
        ('Recognition duration (ms)', None if duration_ms is None else f'{duration_ms:.3f}'),
        ('Status', 'Recognized' if text else 'Recognized (empty transcription)'),
    ))


def numeric_status_section(value, model_loaded):
    if isinstance(value, NumericFailure):
        return Section('Numeric recognition', (Property('Status', 'Failed'), Property('Failure reason', value.error)))
    status = 'Not yet recognized' if model_loaded else 'No numeric model loaded'
    return Section('Numeric recognition', (Property('Status', status),))


def rgb_qimage(image):
    """Copy RGB bytes into Qt-owned storage, independent of the PIL image."""
    if image.mode != 'RGB':
        raise ValueError('Expected an RGB image')
    width, height = image.size
    return QImage(image.tobytes(), width, height, width * 3, QImage.Format.Format_RGB888).copy()


class ImagePreview(QWidget):
    """Fit an image without contributing its native dimensions to layout size."""
    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.setMinimumSize(0, 0)
        self.setFixedHeight(72)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def sizeHint(self):
        return QSize(80, 72)

    def set_image(self, image):
        self.image = QImage() if image is None else rgb_qimage(image)
        self.update()

    def paintEvent(self, event):
        if self.image.isNull() or self.width() < 1:
            return
        scale = min(self.width() / self.image.width(), self.height() / self.image.height())
        width, height = self.image.width() * scale, self.image.height() * scale
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)
        painter.drawImage(QRectF(0, (self.height() - height) / 2, width, height), self.image)


class NumericPreviews(QWidget):
    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        self.text = QLabel(); self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.text.setTextFormat(Qt.TextFormat.PlainText)
        self.text.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        font = self.text.font(); font.setBold(True); font.setPointSize(font.pointSize() + 2); self.text.setFont(font)
        layout.addWidget(self.text)
        row = QHBoxLayout(); layout.addLayout(row)
        self.crop_title = QLabel(); self.input_title = QLabel()
        self.crop_preview = ImagePreview(); self.input_preview = ImagePreview()
        for title, preview in ((self.crop_title, self.crop_preview), (self.input_title, self.input_preview)):
            column = QVBoxLayout(); row.addLayout(column, 1)
            title.setWordWrap(True); title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            column.addWidget(title); column.addWidget(preview)
        self.set_result(None)

    def set_result(self, result):
        self.setVisible(result is not None)
        if result is None:
            self.text.clear(); self.crop_title.clear(); self.input_title.clear()
            self.crop_preview.set_image(None); self.input_preview.set_image(None)
            return
        text = result.inference.text or '(empty prediction)'
        self.text.setText(f'Recognized: {text}')
        for title, preview, image, label in (
            (self.crop_title, self.crop_preview, result.crop_image, 'Original crop'),
            (self.input_title, self.input_preview, getattr(result.inference, 'input_image', None), 'Model input'),
        ):
            title.setText(label if image is None else f'{label} · {image.width} × {image.height} px')
            preview.set_image(image)
