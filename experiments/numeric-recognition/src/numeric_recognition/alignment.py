"""Sparse character-position supervision for the width-preserving CTC model."""
from functools import lru_cache
import math

import torch
from torch.nn import functional as F

from .labels import CTC_BLANK_INDEX, encode_text

IGNORE_INDEX = -100


@lru_cache(maxsize=65_536)
def _targets(text, width, captured_width, intervals):
    """One ordered anchor per glyph; blank outside ink plus one-pixel tolerance.

    Coordinates are half-open captured-pixel bounds. Model columns represent
    pixel centers. Reserve at least one blank between equal adjacent labels.
    Leave non-anchor columns near glyphs unsupervised (CTC resolves alignment).
    """
    labels = encode_text(text)
    if len(labels) != len(intervals) or not labels:
        raise ValueError('Alignment requires one ink interval per character')
    scale = width / captured_width
    bounds = [(left * scale, right * scale) for left, right in intervals]
    result = [CTC_BLANK_INDEX] * width
    for left, right in bounds:
        if not 0 <= left < right <= width + 1e-6:
            raise ValueError('Invalid alignment ink interval')
        start = max(0, math.ceil(left - 1.5))
        stop = min(width, math.floor(right + .5) + 1)
        result[start:stop] = [IGNORE_INDEX] * (stop - start)
    # Constrain anchors to preserve sequence order and CTC repeated-label gaps.
    latest = [width - 1] * len(labels)
    for i in range(len(labels) - 2, -1, -1):
        latest[i] = latest[i + 1] - 1 - (labels[i] == labels[i + 1])
    previous = -1
    for i, (label, (left, right)) in enumerate(zip(labels, bounds, strict=True)):
        earliest = previous + 1 + (i > 0 and label == labels[i - 1])
        if earliest > latest[i]:
            raise ValueError('Insufficient width for ordered alignment anchors')
        anchor = max(earliest, min(latest[i], math.floor((left + right) / 2)))
        if i > 0 and label == labels[i - 1]:
            result[(previous + anchor) // 2] = CTC_BLANK_INDEX
        result[anchor] = label
        previous = anchor
    return tuple(result)


def alignment_targets(record, width):
    """Project saved crop-local ink geometry using the actual rounded input width."""
    return _targets(record['text'], width, record['size'][0], tuple(
        (c['ink_box'][0], c['ink_box'][2]) for c in record['characters']))


def alignment_loss(logits, records, widths):
    """Balance character anchors and background blanks per sample, not per pixel.

    Right padding and uncertain glyph-adjacent frames do not contribute. A
    sample with no supervised background uses its character loss alone.
    """
    targets = torch.full(logits.shape[:2], IGNORE_INDEX, dtype=torch.long)
    for i, (record, width) in enumerate(zip(records, widths.tolist(), strict=True)):
        targets[i, :width] = torch.tensor(alignment_targets(record, width))
    targets = targets.to(logits.device)
    losses = F.cross_entropy(logits.transpose(1, 2), targets, ignore_index=IGNORE_INDEX, reduction='none')
    chars = (targets != IGNORE_INDEX) & (targets != CTC_BLANK_INDEX)
    blanks = targets == CTC_BLANK_INDEX
    char_mean = (losses * chars).sum(1) / chars.sum(1).clamp_min(1)
    blank_count = blanks.sum(1)
    blank_mean = (losses * blanks).sum(1) / blank_count.clamp_min(1)
    return ((char_mean + blank_mean) / (1 + (blank_count > 0).to(logits.dtype))).mean()
