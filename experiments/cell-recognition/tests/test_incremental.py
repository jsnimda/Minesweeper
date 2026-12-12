"""Incremental inference must match complete recognition with current context."""
import numpy as np
import pytest
import torch

from cell_recognition.checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from cell_recognition.incremental import IncrementalBoardSession
from cell_recognition.inference import recognize_board
from cell_recognition.models.architecture import (BOARD_CONTEXT_ARCHITECTURE,
                                                  ADAPTIVE_SURFACE_FILM_ARCHITECTURE)
from test_inference import ALL_ARCHITECTURES, loaded_model


def compare(actual, expected):
    for key in ('x_edges', 'y_edges', 'source_rectangles', 'cell_images', 'extraction_valid',
                'visible_predictions', 'visible_probabilities', 'surface_probabilities',
                'content_probabilities', 'invalid_mass', 'surface_logits', 'content_logits',
                'visible_logits', 'valid_mass'):
        a, b = getattr(actual, key), getattr(expected, key)
        if b is None:
            assert a is None
        elif b.dtype.kind in 'biu':
            np.testing.assert_array_equal(a, b, err_msg=key)
        else:
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=2e-6, err_msg=key)


@pytest.mark.parametrize('architecture', ALL_ARCHITECTURES)
@pytest.mark.parametrize('extractor', [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_repeated_updates_match_full_and_encode_only_dirty(architecture, extractor):
    loaded = loaded_model(architecture, extractor)
    session = IncrementalBoardSession(loaded)
    image = np.random.default_rng(11).integers(0, 256, (48, 64, 3), dtype=np.uint8)
    x, y = np.arange(5) * 16., np.arange(4) * 16.
    calls = []
    hook = loaded.model.encoder.register_forward_pre_hook(lambda _, args: calls.append(args[0].shape[0]))
    initial = session.recognize(image, x, y)
    assert calls == [12]
    assert initial.incremental_workload.cache_reset
    original = initial.visible_probabilities.copy()
    calls.clear()
    same = session.recognize(image, x, y)
    assert calls == []
    assert same.incremental_workload.encoded_slots == 0
    compare(same, initial)
    for row, col in [(1, 2), (0, 0), (2, 3)]:
        image[row * 16 + 8, col * 16 + 8] ^= 255
        calls.clear()
        updated = session.recognize(image, x, y, refresh_cells=[(0, 1), (0, 1)])
        w = updated.incremental_workload
        assert w.changed_indices == (row * 4 + col,)
        assert w.requested_indices == (1,)
        assert w.encoded_indices == tuple(sorted((1, row * 4 + col)))
        assert calls == [2] and w.reused_slots == 10
        assert w.encoder_calls == 1
        if architecture == ADAPTIVE_SURFACE_FILM_ARCHITECTURE:
            assert (w.context_slots, w.surface_classified_slots, w.content_classified_slots) == (12, 12, 2)
        elif architecture == BOARD_CONTEXT_ARCHITECTURE:
            assert (w.context_slots, w.surface_classified_slots, w.content_classified_slots) == (12, 12, 12)
        compare(updated, recognize_board(loaded, image, x, y))
    hook.remove()
    np.testing.assert_array_equal(initial.visible_probabilities, original)


@pytest.mark.parametrize('extractor', [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_fractional_filter_neighbors_and_invalid_slots(extractor):
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, extractor, method='fractional')
    session = IncrementalBoardSession(loaded)
    image = np.zeros((25, 34, 3), np.uint8)
    x, y = [-3., 0., 10.6, 21.2, 34.], [0., 12.3, 25.]
    old = session.recognize(image, x, y)
    image[5, 10] = 255
    updated = session.recognize(image, x, y)
    actual_dirty = np.flatnonzero((old.cell_images != updated.cell_images).reshape(8, -1).any(axis=1))
    assert len(actual_dirty) >= 2
    assert updated.incremental_workload.changed_indices == tuple(actual_dirty)
    compare(updated, recognize_board(loaded, image, x, y))


def test_invalidation_and_failed_update():
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 32, 3), np.uint8)
    x = y = [0, 16, 32]
    initial = session.recognize(image, x, y)
    with pytest.raises(ValueError, match='refresh cell'):
        session.recognize(image, x, y, refresh_cells=[(2, 0)])
    with pytest.raises(ValueError, match='no extraction-valid'):
        session.recognize(image, [-20, -10], y)
    same = session.recognize(image, x, y)
    compare(initial, same)
    assert same.incremental_workload.encoded_slots == 0
    changed = session.recognize(image, [0, 15, 32], y)
    assert changed.incremental_workload.cache_reset and changed.incremental_workload.encoded_slots == 4
    resized = session.recognize(np.pad(image, ((0, 1), (0, 1), (0, 0))), [0, 15, 32], y)
    assert resized.incremental_workload.cache_reset
    same_geometry = session.recognize(image, [0, 15, 32], y)
    assert same_geometry.incremental_workload.cache_reset
    assert not session.recognize(image, [0, 15, 32], y).incremental_workload.cache_reset
    with torch.no_grad():
        next(loaded.model.parameters()).add_(1)
    assert session.recognize(image, [0, 15, 32], y).incremental_workload.cache_reset
    session.reset()
    assert session.recognize(image, x, y).incremental_workload.cache_reset


def test_forced_cells_and_trace_counts_and_transaction(monkeypatch):
    from contextlib import contextmanager
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 48, 3), np.uint8)
    x, y = [0, 16, 32, 48], [0, 16, 32]
    spans = []

    @contextmanager
    def trace(name, **metadata):
        spans.append((name, metadata))
        yield

    original = session.recognize(image, x, y)
    forced = session.recognize(image, x, y, refresh_cells=[(1, 2), (0, 0)], trace=trace)
    assert forced.incremental_workload.changed_indices == ()
    assert forced.incremental_workload.encoded_indices == (0, 5)
    forwards = [meta for name, meta in spans if name == 'Cell encoder forward (host call)']
    assert len(forwards) == 1 and forwards[0]['inputs'] == 2 and forwards[0]['passes'] == 1
    compare(forced, original)
    spans.clear()
    session.recognize(image, x, y, trace=trace)
    assert not any('encoder forward' in name or 'Aggregate board context' == name for name, _ in spans)
    image[8, 8] = 255
    with monkeypatch.context() as patch:
        def fail(*args, **kwargs):
            raise RuntimeError('injected classifier failure')
        patch.setattr(loaded.model, 'classify_surface', fail)
        with pytest.raises(RuntimeError, match='injected classifier failure'):
            session.recognize(image, x, y)
    recovered = session.recognize(image, x, y)
    assert recovered.incremental_workload.changed_indices == (0,)
    compare(recovered, recognize_board(loaded, image, x, y))


@pytest.mark.parametrize('device', ['mps', 'cuda'])
def test_accelerator_incremental_equivalence(device):
    if not (torch.backends.mps.is_available() if device == 'mps' else torch.cuda.is_available()):
        pytest.skip(f'{device} unavailable')
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR, device=device)
    session = IncrementalBoardSession(loaded)
    image = np.random.default_rng(3).integers(0, 256, (40, 60, 3), dtype=np.uint8)
    x, y = [0, 20, 40, 60], [0, 20, 40]
    session.recognize(image, x, y)
    image[10, 10] ^= 255
    actual = session.recognize(image, x, y)
    assert actual.incremental_workload.encoded_indices == (0,)
    compare(actual, recognize_board(loaded, image, x, y))
