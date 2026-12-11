"""Pack equal-height RGB images with zero right padding and literal targets."""

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from PIL import Image
import torch
from torch import Tensor

from ..dataset.crops import input_size, minimum_ctc_width
from ..models import NumericCTCNet


@dataclass(frozen=True)
class NumericBatch:
    images: Tensor
    widths: Tensor
    texts: tuple[str, ...]
    records: tuple[dict, ...]

    @property
    def num_samples(self) -> int:
        return len(self.texts)

    @property
    def padding_fraction(self) -> float:
        return 1. - int(self.widths.sum()) / (self.num_samples * self.images.shape[-1])

    def to(self, device: torch.device | str, *, non_blocking: bool = False) -> "NumericBatch":
        """Keep widths on CPU for CTC lengths and the model's width validation."""
        return replace(self, images=self.images.to(device=device, non_blocking=non_blocking))

    def pin_memory(self) -> "NumericBatch":
        return replace(self, images=self.images.pin_memory())


def collate_numeric(samples: Sequence[tuple[Image.Image, dict]]) -> NumericBatch:
    """Consume preprocessed reader images; never resize or change target text."""
    if not samples:
        raise ValueError("Cannot collate an empty numeric batch")
    height = samples[0][0].height
    if not NumericCTCNet.min_input_height <= height <= NumericCTCNet.max_input_height:
        raise ValueError("Unsupported numeric input height")
    widths, texts, records = [], [], []
    for image, record in samples:
        if image.mode != "RGB" or image.height != height or image.width < 1:
            raise ValueError("Numeric batches require RGB images of equal supported height")
        if image.size != input_size(record["size"]):
            raise ValueError("Preprocessed image size disagrees with record")
        text = record["text"]
        if image.width < minimum_ctc_width(text):
            raise ValueError("Insufficient CTC input width")
        widths.append(image.width)
        texts.append(text)
        records.append(record)
    images = torch.zeros((len(samples), 3, height, max(widths)), dtype=torch.float32)
    for index, (image, _) in enumerate(samples):
        pixels = torch.from_numpy(np.array(image, dtype=np.uint8, copy=True)).permute(2, 0, 1)
        images[index, :, :, :image.width] = pixels.float().div_(255)
    return NumericBatch(images, torch.tensor(widths, dtype=torch.int64), tuple(texts), tuple(records))
