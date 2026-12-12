def test_qt_uses_offscreen_platform_and_unit_device_pixel_ratio(app):
    from PySide6.QtWidgets import QWidget

    widget = QWidget()
    widget.resize(10, 10)
    assert app.platformName() == 'offscreen'
    assert widget.devicePixelRatioF() == 1.0
    assert widget.grab().devicePixelRatio() == 1.0
