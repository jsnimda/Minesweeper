"""Annotation-free literal numeric display transcription."""
from dataclasses import dataclass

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


def recognize_numeric(loaded, image: Image.Image) -> NumericInference:
    """Recognize an RGB crop using a loaded model; logits are uncalibrated."""
    prepared = preprocess_image(image)
    model = getattr(loaded, 'model', loaded)
    device = next(model.parameters()).device
    widths = torch.tensor([prepared.width], dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        logits = model(image_tensor(prepared).unsqueeze(0).to(device), widths)
        text = decode_greedy(logits, widths)[0]
        frames = logits[0, :prepared.width].detach().cpu().clone()
    return NumericInference(text, image.size, prepared.size, prepared.copy(), frames,
                            tuple(frames.argmax(dim=-1).tolist()))
