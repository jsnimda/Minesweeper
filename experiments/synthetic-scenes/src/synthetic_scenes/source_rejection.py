"""Expected, retryable source preparation or observation failures."""


class SourceRejected(ValueError):
    def __init__(self, message, *, reason='observation'):
        super().__init__(message)
        self.reason = reason
