from dataclasses import FrozenInstanceError

import numpy as np
import pytest
import torch

from cell_recognition.checkpoints import (LoadedModel, REFERENCE_EXTRACTOR, TORCH_EXTRACTOR,
                                          load_model_from_checkpoint)
from cell_recognition.data.board import rgb_cells_to_tensor
from cell_recognition.decoding import decode_visible
from cell_recognition.extraction import extract_cells
from cell_recognition.inference import recognize_board
from cell_recognition.rejection import UNKNOWN, UNOBSERVED, RejectionPolicy
from cell_recognition.models import ModelSpec, create_model
from cell_recognition.models.architecture import (ADAPTIVE_SURFACE_FILM_ARCHITECTURE, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE,
                                                  INDEPENDENT_ARCHITECTURE)
from cell_recognition.models.dual_head import DualHeadOutput
from cell_recognition.torch_extraction import extract_cells_torch


ARCHITECTURES = (INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE, BOARD_CONTEXT_ARCHITECTURE)
ALL_ARCHITECTURES = (*ARCHITECTURES, ADAPTIVE_SURFACE_FILM_ARCHITECTURE)


def loaded_model(architecture, extractor, device="cpu", method="hybrid"):
    torch.manual_seed(11)
    spec = ModelSpec(architecture=architecture)
    return LoadedModel(create_model(spec).to(device), spec,
                       {"extraction_implementation": extractor, "resolved_device": "historical",
                        "preprocessing": {"extraction_method": method}})


def test_film_surface_context_bypass(board):
    image, x, y = board
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    with torch.no_grad():
        loaded.model.film.bias.fill_(0.4)
    default = recognize_board(loaded, image, x, y)
    explicit = recognize_board(loaded, image, x, y, bypass_surface_context=False)
    local = recognize_board(loaded, image, x, y, bypass_surface_context=True)
    np.testing.assert_array_equal(default.surface_logits, explicit.surface_logits)
    np.testing.assert_array_equal(default.content_logits, local.content_logits)
    np.testing.assert_array_equal(default.cell_images, local.cell_images)
    np.testing.assert_array_equal(default.extraction_valid, local.extraction_valid)
    with torch.inference_mode():
        size = local.cell_images.shape[2]
        inputs = rgb_cells_to_tensor(local.cell_images.reshape(-1, size, size, 3))
        embeddings = loaded.model.encode_cells(inputs)
        expected = loaded.model.surface_head(loaded.model.surface_projection(embeddings))
    np.testing.assert_allclose(local.surface_logits, expected.numpy().reshape(2, 3, -1), atol=1e-7)
    assert not np.allclose(default.surface_logits, local.surface_logits)


@pytest.mark.parametrize('architecture', (*ARCHITECTURES, ADAPTIVE_SURFACE_PROTO_ARCHITECTURE))
def test_surface_context_bypass_does_not_affect_other_models(board, architecture):
    image, x, y = board
    loaded = loaded_model(architecture, TORCH_EXTRACTOR)
    normal = recognize_board(loaded, image, x, y)
    bypass = recognize_board(loaded, image, x, y, bypass_surface_context=True)
    np.testing.assert_array_equal(normal.visible_probabilities, bypass.visible_probabilities)


@pytest.fixture
def board():
    image = ((np.arange(24 * 29 * 3, dtype=np.uint32) * 17) % 256).astype(np.uint8).reshape(24, 29, 3)
    return image, np.array([-2., 0.5, 12.25, 29.]), np.array([0.25, 10.5, 24.])


@pytest.mark.parametrize("architecture", ARCHITECTURES)
@pytest.mark.parametrize("extractor", [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_direct_extraction_and_model_agreement(board, architecture, extractor):
    image, x, y = board
    loaded = loaded_model(architecture, extractor)
    loaded.model.train()
    result = recognize_board(loaded, image, x, y)
    assert not loaded.model.training
    assert (result.rows, result.columns) == (2, 3)
    assert result.x_edges.dtype == result.y_edges.dtype == np.float64
    assert result.source_rectangles.shape == (2, 3, 4) and result.source_rectangles.dtype == np.float64
    assert result.cell_images.shape == (2, 3, 32, 32, 3) and result.cell_images.dtype == np.uint8
    assert result.extraction_valid.shape == (2, 3) and result.extraction_valid.dtype == np.bool_
    assert result.visible_predictions.shape == (2, 3) and result.visible_predictions.dtype == np.int64
    assert result.visible_probabilities.shape == (2, 3, 16)
    assert np.issubdtype(result.visible_probabilities.dtype, np.floating)
    np.testing.assert_allclose(result.visible_probabilities.sum(axis=-1), 1, atol=1e-6)
    np.testing.assert_array_equal(result.confidence, result.visible_probabilities.max(axis=-1))
    np.testing.assert_array_equal(result.extraction_valid, [[False, True, True], [False, True, True]])
    assert all(value >= 0 for value in vars(result.timing).values())
    with pytest.raises(FrozenInstanceError):
        result.x_edges = x

    if extractor == REFERENCE_EXTRACTOR:
        direct = extract_cells(image, x, y)
        cells, mask = torch.from_numpy(direct.images), torch.from_numpy(direct.valid)
    else:
        direct = extract_cells_torch(torch.from_numpy(image), x, y)
        cells, mask = direct.images, direct.valid
    np.testing.assert_array_equal(result.cell_images, cells.numpy())
    np.testing.assert_array_equal(result.source_rectangles, direct.source_rectangles)
    inputs = rgb_cells_to_tensor(cells.numpy().reshape(-1, 32, 32, 3))
    with torch.inference_mode():
        if architecture == BOARD_CONTEXT_ARCHITECTURE:
            output = loaded.model(inputs, torch.tensor([0, 6]), mask.reshape(-1))
        else:
            output = loaded.model(inputs)
        if architecture == INDEPENDENT_ARCHITECTURE:
            probabilities = output.softmax(-1)
            predictions = probabilities.argmax(-1)
            assert result.surface_probabilities is result.content_probabilities is result.invalid_mass is None
            assert result.surface_logits is result.content_logits is result.valid_mass is None
            np.testing.assert_allclose(result.visible_logits, output.numpy().reshape(2, 3, 16), atol=1e-7)
        else:
            decoded = decode_visible(output)
            assert result.visible_logits is None
            np.testing.assert_allclose(result.surface_logits, output.surface_logits.numpy().reshape(2, 3, 2), atol=1e-7)
            np.testing.assert_allclose(result.content_logits, output.content_logits.numpy().reshape(2, 3, 15), atol=1e-7)
            np.testing.assert_allclose(result.valid_mass, decoded.valid_mass.numpy().reshape(2, 3), atol=1e-7)
            probabilities, predictions = decoded.conditional_visible_probabilities, decoded.visible_predictions
            for actual, expected, shape in ((result.surface_probabilities, decoded.surface_probabilities, (2, 3, 2)),
                                            (result.content_probabilities, decoded.content_probabilities, (2, 3, 15)),
                                            (result.invalid_mass, decoded.invalid_mass, (2, 3))):
                assert actual.shape == shape
                np.testing.assert_allclose(actual, expected.numpy().reshape(shape), atol=1e-7)
    np.testing.assert_allclose(result.visible_probabilities, probabilities.numpy().reshape(2, 3, 16), atol=1e-7)
    np.testing.assert_array_equal(result.visible_predictions, predictions.numpy().reshape(2, 3))
    decisions = result.decide()
    np.testing.assert_array_equal(decisions.visible.prediction,
                                  np.where(result.extraction_valid, result.visible_predictions, UNOBSERVED))
    strict = result.decide(RejectionPolicy(min_visible_confidence=1.))
    np.testing.assert_array_equal(strict.visible.prediction, np.where(result.extraction_valid, UNKNOWN, UNOBSERVED))
    np.testing.assert_array_equal(result.visible_predictions, predictions.numpy().reshape(2, 3))


def test_context_receives_complete_board_and_mask(board):
    image, x, y = board
    loaded = loaded_model(BOARD_CONTEXT_ARCHITECTURE, TORCH_EXTRACTOR)
    calls = []
    def inspect(module, args):
        images, offsets, mask = args
        calls.append((images.shape, offsets.cpu().tolist(), mask.cpu().tolist(), torch.is_grad_enabled()))
    handle = loaded.model.register_forward_pre_hook(inspect)
    recognize_board(loaded, image, x, y)
    handle.remove()
    assert calls == [((6, 3, 32, 32), [0, 6], [False, True, True, False, True, True], False)]


@pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
@pytest.mark.parametrize("extractor", [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_zero_valid_cells_rejected(architecture, extractor):
    with pytest.raises(ValueError, match="no extraction-valid cells"):
        recognize_board(loaded_model(architecture, extractor), np.zeros((4, 4, 3), np.uint8), [5, 6], [0, 1])


@pytest.mark.parametrize("image,x,y", [
    (np.zeros((2, 2), np.uint8), [0, 1], [0, 1]),
    (np.zeros((2, 2, 3), np.float32), [0, 1], [0, 1]),
    (np.zeros((0, 2, 3), np.uint8), [0, 1], [0, 1]),
    (np.zeros((2, 2, 3), np.uint8), [0, 0], [0, 1]),
    (np.zeros((2, 2, 3), np.uint8), [0, 1], [0, float("nan")]),
])
def test_invalid_input(image, x, y):
    with pytest.raises(ValueError):
        recognize_board(loaded_model(INDEPENDENT_ARCHITECTURE, TORCH_EXTRACTOR), image, x, y)


@pytest.mark.parametrize("architecture", ALL_ARCHITECTURES)
def test_nonfinite_outputs_rejected(board, architecture, monkeypatch):
    loaded = loaded_model(architecture, REFERENCE_EXTRACTOR)
    def bad(*args):
        if architecture == INDEPENDENT_ARCHITECTURE:
            return torch.full((6, 16), float("nan"))
        return DualHeadOutput(torch.full((6, 2), float("inf")), torch.zeros(6, 15))
    monkeypatch.setattr(loaded.model, "forward", bad)
    with pytest.raises(ValueError, match="finite"):
        recognize_board(loaded, *board)


def test_legacy_checkpoint_defaults_to_reference_without_dataset(board, monkeypatch):
    spec = ModelSpec()
    model = create_model(spec)
    state = {"architecture": spec.architecture, "model_config": {
        "input_channels": 3, "input_height": 32, "input_width": 32,
        "embedding_dim": 64, "output_taxonomy": spec.output_taxonomy},
        "model_state": model.state_dict(), "history": [{"validation": {}}]}
    for key in ("checkpoint_version", "kind", "run_id", "epoch", "optimizer_updates", "best_epoch",
                "best_metric", "selection_metric", "preprocessing", "labels", "dataset", "config"):
        state[key] = None
    monkeypatch.setattr("cell_recognition.checkpoints.read_checkpoint", lambda path: state)
    loaded = load_model_from_checkpoint("unused", device="cpu")
    assert loaded.metadata["extraction_implementation"] == REFERENCE_EXTRACTOR
    result = recognize_board(loaded, *board)
    np.testing.assert_array_equal(result.cell_images, extract_cells(*board).images)


@pytest.mark.parametrize("device", ["cuda", "mps"])
@pytest.mark.parametrize("extractor", [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
@pytest.mark.parametrize("architecture", [BOARD_CONTEXT_ARCHITECTURE, ADAPTIVE_SURFACE_FILM_ARCHITECTURE])
def test_accelerator_device_and_cpu_outputs(board, device, extractor, architecture):
    available = torch.cuda.is_available() if device == "cuda" else torch.backends.mps.is_available()
    if not available:
        pytest.skip(f"{device} unavailable")
    loaded = loaded_model(architecture, extractor, device)
    seen = []
    def inspect(module, args):
        seen.append((args[0].device.type, args[1].device.type, args[2].device.type))
    handle = loaded.model.register_forward_pre_hook(inspect)
    result = recognize_board(loaded, *board)
    handle.remove()
    assert seen == [(device, device, device)]
    assert next(loaded.model.parameters()).device.type == device
    assert isinstance(result.cell_images, np.ndarray) and isinstance(result.visible_probabilities, np.ndarray)


@pytest.mark.parametrize("extractor", [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
@pytest.mark.parametrize("method", ["fractional", "hybrid"])
@pytest.mark.parametrize("pitch_x,pitch_y,size", [(5.5, 6.5, 8), (12.25, 13.75, 13), (13.25, 13.25, 13),
                                                (35.5, 36.5, 32)])
def test_adaptive_direct_extraction_and_complete_board(extractor, method, pitch_x, pitch_y, size):
    image = (np.arange(100 * 150 * 3, dtype=np.uint32) % 251).astype(np.uint8).reshape(100, 150, 3)
    x = np.array([-pitch_x / 2, pitch_x / 2, 1.5 * pitch_x, 2.5 * pitch_x])
    y = np.array([.25, .25 + pitch_y, .25 + 2 * pitch_y])
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, extractor, method=method)
    seen = []
    def inspect(module, args):
        images, offsets, mask = args
        seen.append((tuple(images.shape), offsets.tolist(), mask.tolist(), torch.is_grad_enabled()))
    handle = loaded.model.register_forward_pre_hook(inspect)
    result = recognize_board(loaded, image, x, y)
    handle.remove()
    assert seen == [((6, 3, size, size), [0, 6], [False, True, True, False, True, True], False)]
    options = dict(output_height=size, output_width=size, extraction_method=method)
    direct = (extract_cells(image, x, y, **options) if extractor == REFERENCE_EXTRACTOR
              else extract_cells_torch(torch.from_numpy(image), x, y, **options))
    cells = np.asarray(direct.images)
    mask = np.asarray(direct.valid)
    np.testing.assert_array_equal(result.x_edges, x)
    np.testing.assert_array_equal(result.y_edges, y)
    np.testing.assert_array_equal(result.cell_images, cells)
    np.testing.assert_array_equal(result.source_rectangles, direct.source_rectangles)
    np.testing.assert_array_equal(result.extraction_valid, mask)
    inputs = rgb_cells_to_tensor(cells.reshape(-1, size, size, 3))
    with torch.inference_mode():
        output = loaded.model(inputs, torch.tensor([0, 6]), torch.from_numpy(mask.reshape(-1)))
        decoded = decode_visible(output)
    for actual, expected, shape in (
        (result.surface_logits, output.surface_logits, (2, 3, 2)),
        (result.content_logits, output.content_logits, (2, 3, 15)),
        (result.surface_probabilities, decoded.surface_probabilities, (2, 3, 2)),
        (result.content_probabilities, decoded.content_probabilities, (2, 3, 15)),
        (result.visible_probabilities, decoded.conditional_visible_probabilities, (2, 3, 16)),
        (result.visible_predictions, decoded.visible_predictions, (2, 3)),
        (result.valid_mass, decoded.valid_mass, (2, 3)),
        (result.invalid_mass, decoded.invalid_mass, (2, 3)),
    ):
        np.testing.assert_allclose(actual, expected.numpy().reshape(shape), atol=1e-7)
    assert result.visible_logits is None
