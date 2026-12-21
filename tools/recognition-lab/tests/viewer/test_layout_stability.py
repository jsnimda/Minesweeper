import pytest
from PIL import Image
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget

from recognition_lab.viewer.image_viewer import ImageViewer
from recognition_lab.viewer.viewport import ViewportTransform


def landmarks(canvas):
    x, y = canvas.window_origin()
    transform = canvas.transform.panned(x, y)
    return tuple(value for point in ((0.25, 1.5), (23.75, 2.25), (4.5, 17.125))
                 for value in transform.to_viewport(*point))


def test_canvas_and_ancestor_geometry(widget_parent, app):
    ancestor = QWidget(widget_parent)
    ancestor.setGeometry(28, 33, 500, 480)
    canvas = ImageViewer(ancestor)
    canvas.setGeometry(12, 19, 410, 390)
    widget_parent.resize(700, 650)
    widget_parent.show()
    canvas.set_image(Image.new('RGB', (420, 400)))
    canvas.set_transform(ViewportTransform(1.37, -81.125, -90.375))
    initial = landmarks(canvas)
    for _ in range(10):
        canvas.move(41, 56)
        assert landmarks(canvas) == pytest.approx(initial)
        canvas.resize(310, 325)
        assert landmarks(canvas) == pytest.approx(initial)
        assert canvas.minimap.x() == canvas.width() - canvas.minimap.width() - 8
        assert canvas.minimap.y() == canvas.height() - canvas.minimap.height() - 8
        ancestor.move(62, 85)
        assert landmarks(canvas) == pytest.approx(initial)
        canvas.setGeometry(12, 19, 410, 390)
        ancestor.move(28, 33)
        app.processEvents()
        assert landmarks(canvas) == initial


def test_navigation_and_deferred_description_layout(widget_parent, app):
    layout = QVBoxLayout(widget_parent)
    description = QLabel('Evidence')
    description.setWordWrap(True)
    canvas = ImageViewer()
    layout.addWidget(description)
    layout.addWidget(canvas, 1)
    widget_parent.resize(550, 500)
    widget_parent.show()
    app.processEvents()
    canvas.set_image(Image.new('RGB', (600, 500)))
    canvas.fit()
    assert canvas.transform == ViewportTransform.fit(*canvas.image_size, canvas.width(), canvas.height())

    for text, navigate in (
        ('Evidence\nPrediction loading', canvas.actual_size),
        ('Evidence', lambda: canvas.set_transform(canvas.transform.panned(5.125, -7.25))),
        ('Prediction details ' * 24, lambda: canvas.fit_region((35, 40, 135, 160))),
        ('Evidence', lambda: canvas.zoom_by(1.25)),
        ('Evidence\nPrediction failed', lambda: canvas.center_on_image(40, 55)),
    ):
        previous_height = description.height()
        description.setText(text)
        navigate()
        expected = landmarks(canvas)
        app.processEvents()
        assert description.height() != previous_height
        assert landmarks(canvas) == pytest.approx(expected)

    canvas.fit()
    description.setText('Evidence')
    app.processEvents()
    assert canvas.mode == 'fit'
    assert canvas.transform == ViewportTransform.fit(*canvas.image_size, canvas.width(), canvas.height())
