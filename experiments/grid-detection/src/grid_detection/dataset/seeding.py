"""Stable identities for detection scene attempts and historical analysis."""


def sample_attempt_seed(seed, split, index, attempt, stream):
    return f'{seed}:{split}:{index}:{attempt}:{stream}'
