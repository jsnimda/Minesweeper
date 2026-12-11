import torch
from PIL import Image

from numeric_recognition.inference import recognize_numeric
from numeric_recognition.labels import CTC_BLANK_INDEX, encode_text
from numeric_recognition.preprocessing import image_tensor, preprocess_image


class FixedModel(torch.nn.Module):
    def __init__(self, path):
        super().__init__()
        self.parameter = torch.nn.Parameter(torch.zeros(()))
        self.path = path

    def forward(self, images, widths):
        assert not torch.is_grad_enabled()
        assert not self.training
        assert widths.tolist() == [images.shape[-1]]
        logits = torch.full((1, images.shape[-1], 13), -10.)
        logits[:, :, CTC_BLANK_INDEX] = 10
        for index, token in enumerate(self.path):
            logits[0, index, :] = -10
            logits[0, index, token] = 10
        return logits


def test_preprocessing_sizes_and_rgb():
    image = Image.new('RGB', (10, 10), (255, 128, 0))
    assert preprocess_image(image) is image
    assert preprocess_image(Image.new('RGB', (5, 4))).size == (10, 8)
    assert preprocess_image(Image.new('RGB', (100, 96))).size == (50, 48)
    assert torch.allclose(image_tensor(image)[:, 0, 0], torch.tensor([1., 128 / 255, 0.]))


def test_literal_ctc_and_empty_without_annotations():
    blank = CTC_BLANK_INDEX
    path = [*encode_text('-'), 0, 0, blank, 0, *encode_text(':1')]
    image = Image.new('RGB', (12, 8))
    result = recognize_numeric(FixedModel(path), image)
    assert result.text == '-00:1'
    assert result.original_size == result.input_size == image.size
    assert result.frame_path[:len(path)] == tuple(path)
    assert result.frame_logits.shape == (12, 13)
    assert recognize_numeric(FixedModel([]), image).text == ''
