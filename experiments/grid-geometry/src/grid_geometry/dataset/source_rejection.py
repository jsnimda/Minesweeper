"""Expected source or observation rejection, suitable for bounded retries."""


class SourceRejected(ValueError):
    """A valid sampled source cannot produce the requested observation."""

    def __init__(self, message, *, reason="observation"):
        super().__init__(message)
        self.reason = reason
