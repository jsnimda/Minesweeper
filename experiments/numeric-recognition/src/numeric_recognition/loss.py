"""CTC training objective for literal numeric display transcriptions."""

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from ._sequence import validate_logits, validate_widths
from .labels import CTC_BLANK_INDEX, encode_text


def ctc_loss(
    logits: Tensor, texts: Sequence[str], widths: Tensor | None = None, *,
    reduction: str = "mean",
) -> Tensor:
    """Compute CTC from raw (B, W, 13) logits and exact display strings.

    Supply valid input widths when right padding is present. Reject impossible
    alignments rather than silently zeroing their loss. Empty transcriptions
    are permitted for explicitly text-free examples, not unreadable displays.
    Reduction follows PyTorch CTC (mean divides by clamped target length).
    MPS uses a differentiable CPU loss fallback; CNN execution stays on MPS.
    """
    validate_logits(logits)
    lengths = validate_widths(widths, logits.shape[0], logits.shape[1])
    if isinstance(texts, str) or len(texts) != logits.shape[0]:
        raise ValueError("Expected one transcription per batch item")
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"Unsupported CTC reduction: {reduction!r}")
    targets = [encode_text(text) for text in texts]
    for index, (target, width) in enumerate(zip(targets, lengths.tolist(), strict=True)):
        minimum = len(target) + sum(a == b for a, b in zip(target, target[1:]))
        if minimum > width:
            raise ValueError(f"CTC target {index} requires {minimum} positions, got {width}")

    # Promote reduced-precision logits for numerical stability and CTC backend
    # support. Moving to CPU on MPS retains the gradient through the copy.
    working = logits.cpu() if logits.device.type == "mps" else logits
    if working.dtype in (torch.float16, torch.bfloat16):
        working = working.float()
    target_lengths = torch.tensor([len(target) for target in targets], dtype=torch.int64)
    flat_targets = torch.tensor(
        [token for target in targets for token in target],
        dtype=torch.int64,
        device=working.device,
    )
    loss = F.ctc_loss(
        F.log_softmax(working, dim=-1).transpose(0, 1),
        flat_targets,
        lengths,
        target_lengths,
        blank=CTC_BLANK_INDEX,
        reduction=reduction,
        zero_infinity=False,
    )
    return loss.to(logits.device)
