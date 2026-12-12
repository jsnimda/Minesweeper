def deliver(app, operations):
    # Drain queued signals only after the short fixture job has returned.
    worker = operations.worker
    assert worker.wait(5000)
    assert operations.active
    app.processEvents()
    assert not operations.active and operations.operation is None
    return worker
