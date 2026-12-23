def delete_widget(widget):
    """Destroy this widget and its children without running unrelated events."""
    from PySide6.QtCore import QEvent
    from PySide6.QtWidgets import QApplication

    widget.deleteLater()
    QApplication.sendPostedEvents(widget, QEvent.Type.DeferredDelete)


def wait_until(predicate, description, *, timeout_ms=5000):
    """Check a GUI predicate after event dispatch, with a diagnostic deadline."""
    from PySide6.QtCore import QAbstractEventDispatcher, QEventLoop, QTimer

    if predicate():
        return
    loop = QEventLoop()
    deadline = QTimer()
    deadline.setSingleShot(True)
    deadline.timeout.connect(loop.quit)
    dispatcher = QAbstractEventDispatcher.instance()

    def check():
        if predicate():
            loop.quit()

    dispatcher.aboutToBlock.connect(check)
    try:
        deadline.start(timeout_ms)
        loop.exec()
    finally:
        deadline.stop()
        dispatcher.aboutToBlock.disconnect(check)
    assert predicate(), f'Timed out waiting for {description}'


def hold_single_shots(monkeypatch, timer):
    """Record requested delays and hold callbacks until the test delivers them."""
    pending = []
    monkeypatch.setattr(timer, 'singleShot', lambda delay, callback: pending.append((delay, callback)))
    return pending
