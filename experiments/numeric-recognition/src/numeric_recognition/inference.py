"""Annotation-free literal numeric display transcription."""
from dataclasses import dataclass
from contextlib import nullcontext

import torch
from PIL import Image

from .decoding import decode_greedy
from .preprocessing import image_tensor, preprocess_image


@dataclass(frozen=True)
class NumericInference:
    text: str
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    input_image: Image.Image
    frame_logits: torch.Tensor
    frame_path: tuple[int, ...]


def _describe_tensors(trace, entries):
    describe = getattr(trace, 'describe_tensors', None)
    return None if describe is None else describe(entries)


def recognize_numeric(loaded, image: Image.Image, *, trace=None) -> NumericInference:
    """Recognize an RGB crop using a loaded model; logits are uncalibrated.

    Optional trace(name, **metadata) records host spans via a context manager;
    the model-call interval is not a synchronized device interval.
    """
    trace = trace if trace is not None else lambda *args, **kwargs: nullcontext()
    with trace("Numeric preprocessing"):
        prepared = preprocess_image(image)
    model = getattr(loaded, 'model', loaded)
    device = next(model.parameters()).device
    widths = torch.tensor([prepared.width], dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        with trace("Numeric input preparation", device=device):
            inputs = image_tensor(prepared).unsqueeze(0).to(device)
        logits = None
        with trace("Numeric model forward (host call)", inputs=1, passes=1, device=device,
                   forward_subsystem="numeric", forward_operation="ctc",
                   input_tensors=_describe_tensors(trace, (("images", inputs, "NCHW"), ("widths", widths, "N"))),
                   output_tensors=lambda: _describe_tensors(trace, (("logits", logits, "NTC"),))):
            logits = model(inputs, widths)
        with trace("CTC decoding", device=device):
            text = decode_greedy(logits, widths)[0]
        with trace("Numeric output materialization", device=device):
            frames = logits[0, :prepared.width].detach().cpu().clone()
    return NumericInference(text, image.size, prepared.size, prepared.copy(), frames,
                            tuple(frames.argmax(dim=-1).tolist()))
