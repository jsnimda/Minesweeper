"""Expected source or observation rejection, suitable for bounded retries."""


class SourceRejected(ValueError):
    """A valid sampled source cannot produce the requested observation."""
