"""Greedy CTC transcription, independent of numeric interpretation."""

from collections.abc import Sequence
from numbers import Integral

from torch import Tensor

from ._sequence import validate_logits, validate_widths
from .labels import CHARACTERS, CTC_BLANK_INDEX, NUM_CLASSES


def collapse_ctc_path(path: Sequence[int]) -> str:
    """Merge adjacent identical IDs before removing CTC blanks."""
    characters = []
    previous = None
    for index in path:
        if (not isinstance(index, Integral) or isinstance(index, bool)
                or not 0 <= index < NUM_CLASSES):
            raise ValueError(f"Invalid CTC token ID: {index!r}")
        if index != previous and index != CTC_BLANK_INDEX:
            characters.append(CHARACTERS[index])
        previous = index
    return "".join(characters)


def decode_greedy(logits: Tensor, widths: Tensor | None = None) -> list[str]:
    """Decode the best frame-level path of each image, ignoring right padding.

    This is not necessarily the most probable complete transcription. Empty
    output means all valid positions selected blank, not a calibrated rejection.
    """
    validate_logits(logits)
    lengths = validate_widths(widths, logits.shape[0], logits.shape[1])
    paths = logits.detach().argmax(dim=-1).cpu().tolist()
    return [collapse_ctc_path(path[:width]) for path, width in zip(paths, lengths.tolist(), strict=True)]
