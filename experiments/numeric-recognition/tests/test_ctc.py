from itertools import product

import pytest
import torch
from torch.nn import functional as F

from numeric_recognition.decoding import collapse_ctc_path, decode_greedy
from numeric_recognition.labels import CHARACTERS, CTC_BLANK_INDEX, NUM_CLASSES, encode_text
from numeric_recognition.loss import ctc_loss


def test_character_ids():
    assert CHARACTERS == tuple("0123456789-:")
    assert CTC_BLANK_INDEX == 12
    assert NUM_CLASSES == 13
    assert encode_text("007-:") == (0, 0, 7, 10, 11)
    assert encode_text("") == ()


@pytest.mark.parametrize("text", ["1.2", " 12", "+1", "１２", "∅"])
def test_unsupported_character(text):
    with pytest.raises(ValueError, match="Unsupported numeric character"):
        encode_text(text)


def test_nonstring_target():
    with pytest.raises(TypeError, match="string transcription"):
        encode_text(123)


@pytest.mark.parametrize("path,text", [
    ([12, 0, 0, 12, 3, 3, 7, 7, 12], "037"),
    ([0, 12, 0, 12, 0], "000"),
    ([1, 1, 12, 1, 11, 11, 1, 12, 1], "11:11"),
    ([10, 10, 0, 5], "-05"),
    ([12, 12], ""),
    ([], ""),
])
def test_collapse_path(path, text):
    assert collapse_ctc_path(path) == text


@pytest.mark.parametrize("token", [-1, 13, 1.5, True, "1"])
def test_invalid_token(token):
    with pytest.raises(ValueError, match="Invalid CTC token"):
        collapse_ctc_path([token])


def test_greedy_uses_only_valid_width():
    paths = torch.tensor([[0, 12, 0, 12, 0, 9, 8], [10, 0, 5, 5, 12, 12, 12]])
    logits = F.one_hot(paths, NUM_CLASSES).float() * 10
    assert decode_greedy(logits, torch.tensor([5, 7])) == ["000", "-05"]
    assert decode_greedy(logits) == ["00098", "-05"]


def test_ctc_loss_matches_enumerated_alignments():
    # Enumerate every path for a short repeated-character target. This is
    # independent of the dynamic programming implementation in PyTorch.
    torch.manual_seed(42)
    logits = torch.randn(1, 4, NUM_CLASSES, dtype=torch.float64, requires_grad=True)
    probabilities = logits.softmax(dim=-1)[0]
    mass = sum(torch.stack([probabilities[i, token] for i, token in enumerate(path)]).prod()
               for path in product((0, CTC_BLANK_INDEX), repeat=4)
               if collapse_ctc_path(path) == "00")
    actual = ctc_loss(logits, ["00"], reduction="sum")
    expected = -mass.log()
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
    actual_grad, = torch.autograd.grad(actual, logits)
    expected_grad, = torch.autograd.grad(expected, logits)
    torch.testing.assert_close(actual_grad, expected_grad, atol=1e-12, rtol=1e-12)


def test_empty_transcription_means_all_blank():
    logits = torch.randn(1, 4, NUM_CLASSES, dtype=torch.float64)
    actual = ctc_loss(logits, [""], reduction="sum")
    expected = -logits.log_softmax(dim=-1)[0, :, CTC_BLANK_INDEX].sum()
    torch.testing.assert_close(actual, expected)


def test_reduction_and_valid_widths():
    logits = torch.randn(2, 9, NUM_CLASSES, dtype=torch.float64)
    widths = torch.tensor([5, 9])
    texts = ["000", ""]
    losses = ctc_loss(logits, texts, widths, reduction="none")
    expected = torch.stack([ctc_loss(logits[i:i + 1, :width], [text], reduction="sum")
                            for i, (text, width) in enumerate(zip(texts, widths.tolist(), strict=True))])
    torch.testing.assert_close(losses, expected)
    torch.testing.assert_close(ctc_loss(logits, texts, widths, reduction="sum"), losses.sum())
    torch.testing.assert_close(ctc_loss(logits, texts, widths), (losses / torch.tensor([3, 1])).mean())


@pytest.mark.parametrize("text,width,minimum", [("000", 4, 5), ("123", 2, 3), ("11:11", 6, 7)])
def test_infeasible_target_rejected(text, width, minimum):
    with pytest.raises(ValueError, match=f"requires {minimum} positions, got {width}"):
        ctc_loss(torch.rand(1, 10, NUM_CLASSES), [text], torch.tensor([width]))


def test_reduced_precision_promoted_for_ctc():
    logits = torch.randn(1, 5, NUM_CLASSES).half().requires_grad_()
    loss = ctc_loss(logits, ["000"])
    assert loss.dtype == torch.float32
    loss.backward()
    assert torch.isfinite(logits.grad).all()


@pytest.mark.parametrize("function", [lambda logits, widths: ctc_loss(logits, ["0"], widths), decode_greedy])
def test_sequence_validation(function):
    with pytest.raises(ValueError, match="logits"):
        function(torch.zeros(1, 4, 12), None)
    with pytest.raises(TypeError, match="floating-point"):
        function(torch.zeros(1, 4, 13, dtype=torch.int64), None)
    with pytest.raises(ValueError, match="Widths"):
        function(torch.zeros(1, 4, 13), torch.tensor([5]))


def test_target_batch_and_reduction_validation():
    logits = torch.rand(2, 6, NUM_CLASSES)
    for texts in (["0"], "00"):
        with pytest.raises(ValueError, match="one transcription"):
            ctc_loss(logits, texts)
    with pytest.raises(ValueError, match="reduction"):
        ctc_loss(logits, ["0", "1"], reduction="invalid")
