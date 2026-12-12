"""Incremental inference must match complete recognition with current context."""
import numpy as np
import pytest
import torch

from cell_recognition import inference
from cell_recognition.checkpoints import REFERENCE_EXTRACTOR, TORCH_EXTRACTOR
from cell_recognition.data.board import rgb_cells_to_tensor
from cell_recognition.models.architecture import INDEPENDENT_ARCHITECTURE, DUAL_HEAD_ARCHITECTURE
from cell_recognition.encoder_batch import ENCODER_BATCH_BUCKETS, EncoderBatchPolicy, resolve_batch_policy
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


def test_encoder_batch_policy():
    policy = EncoderBatchPolicy()
    native = EncoderBatchPolicy('native')
    assert policy.active_buckets == ENCODER_BATCH_BUCKETS == (16, 32, 64, 128, 256)
    assert resolve_batch_policy('mps:0') == policy
    assert resolve_batch_policy('cpu') == resolve_batch_policy('cuda:0') == native
    assert resolve_batch_policy('mps', native).active_buckets == ()
    for n, bucket in [(0, None), (1, 16), (11, 16), (16, 16), (17, 32), (32, 32),
                      (33, 64), (64, 64), (65, 128), (128, 128), (129, 256),
                      (256, 256), (257, None), (6000, None)]:
        assert policy.bucket_for(n) == bucket
        assert native.bucket_for(n) is None
    with pytest.raises(ValueError):
        EncoderBatchPolicy('automatic')
    with pytest.raises(ValueError):
        policy.bucket_for(-1)
    with pytest.raises(TypeError):
        resolve_batch_policy('cpu', 'native')


@pytest.mark.parametrize('buckets', [None, (), [1], (0,), (-1,), (True,), (1.5,), ('2',), (8, 8), (8, 4)])
def test_invalid_buckets(buckets):
    with pytest.raises(ValueError, match='buckets'):
        EncoderBatchPolicy(buckets=buckets)


@pytest.mark.parametrize('device', ['cpu', 'mps', 'cuda'])
@pytest.mark.parametrize('architecture', ALL_ARCHITECTURES)
@pytest.mark.parametrize('extractor', [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_selected_updates_match_full_and_preserve_omitted_evidence(device, architecture, extractor):
    if device == 'mps' and not torch.backends.mps.is_available() or device == 'cuda' and not torch.cuda.is_available():
        pytest.skip(f'{device} unavailable')
    loaded = loaded_model(architecture, extractor, device=device)
    session = IncrementalBoardSession(loaded)
    image = np.random.default_rng(5).integers(0, 256, (48, 48, 3), dtype=np.uint8)
    x, y = np.arange(-1, 4) * 16., np.arange(4) * 16.
    calls = []

    def record(module, args):
        assert not module.training and torch.is_inference_mode_enabled()
        batch, = args
        assert batch.device.type == device and batch.dtype == torch.float32 and batch.is_contiguous()
        calls.append(batch.cpu())

    hook = loaded.model.encoder.register_forward_pre_hook(record)
    loaded.model.train()
    initial = session.recognize_full(image, x, y)
    assert not initial.extraction_valid[:, 0].any()
    init = initial.incremental_workload
    assert not init.targeted and init.compared_slots == 0 and init.changed_slots is None
    assert init.extracted_slots == init.physical_encoder_inputs == 12 and len(calls) == 1
    calls.clear()
    same = session.update_cells(image.copy(), x, y, [(1, 2), (0, 0), (1, 2)])
    assert same.incremental_workload.requested_indices == (0, 6)
    assert same.incremental_workload.verified_unchanged_slots == 2 and not calls
    compare(same, initial)

    retained = session._cache.embeddings.clone()
    modified = image.copy()
    modified[24, 24] ^= 255
    modified[40, 8] ^= 255
    actual = session.update_cells(modified, x, y, [(1, 2), (0, 0), (1, 2), (0, 3)],
                                  batch_policy=EncoderBatchPolicy())
    work = actual.incremental_workload
    assert work.requested_indices == (0, 3, 6) and work.encoded_indices == work.changed_indices == (6,)
    assert work.extracted_slots == work.compared_slots == work.requested_slots == 3
    assert (work.verified_unchanged_slots, work.unrequested_slots, work.reused_slots) == (2, 9, 11)
    assert work.normalized_slots == work.encoded_slots == work.encoder_calls == 1
    assert work.physical_encoder_inputs == work.bucket_size == 16
    assert work.padded_encoder_inputs == 15 and work.batch_utilization == 1/16
    batch, = calls
    expected = rgb_cells_to_tensor(actual.cell_images[1, 2][None])
    torch.testing.assert_close(batch, expected.expand_as(batch), rtol=0, atol=0)
    np.testing.assert_array_equal(actual.cell_images[2, 1], initial.cell_images[2, 1])
    torch.testing.assert_close(session._cache.embeddings[9], retained[9], atol=0, rtol=0)
    if architecture == INDEPENDENT_ARCHITECTURE:
        assert work.visible_classified_slots == 1
    elif architecture == DUAL_HEAD_ARCHITECTURE:
        assert work.surface_classified_slots == work.content_classified_slots == 1
    else:
        assert work.context_slots == work.surface_classified_slots == 12
        assert work.content_classified_slots == (12 if architecture == BOARD_CONTEXT_ARCHITECTURE else 1)
    partial = image.copy()
    partial[24, 24] ^= 255
    compare(actual, recognize_board(loaded, partial, x, y))
    calls.clear()
    recovered = session.update_cells(modified.copy(), x, y, [(2, 1)])
    assert recovered.incremental_workload.changed_indices == (9,)
    assert [len(b) for b in calls] == ([16] if device == 'mps' else [1])
    compare(recovered, recognize_board(loaded, modified, x, y))
    native = session.update_cells(image, x, y, [(1, 2), (2, 1)], batch_policy=EncoderBatchPolicy('native'))
    assert native.incremental_workload.physical_encoder_inputs == 2
    compare(native, initial)
    hook.remove()


@pytest.mark.parametrize('extractor', [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_fractional_filter_neighbors_and_invalid_slots(extractor):
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, extractor, method='fractional')
    session = IncrementalBoardSession(loaded)
    image = np.zeros((25, 34, 3), np.uint8)
    x, y = [-3., 0., 10.6, 21.2, 34.], [0., 12.3, 25.]
    old = session.recognize_full(image, x, y)
    image[5, 10] = 255
    updated = session.update_cells(image, x, y, [(0, 0), (0, 1), (0, 2)])
    assert updated.incremental_workload.changed_indices == (1, 2)
    assert not updated.extraction_valid[0, 0]
    compare(updated, recognize_board(loaded, image, x, y))
    assert not old.cell_images.any()


def test_explicit_initialization_and_compatibility():
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 32, 3), np.uint8)
    x = y = [0, 16, 32]
    with pytest.raises(ValueError, match='recognize_full'):
        session.update_cells(image, x, y, [])
    init = session.recognize_full(image, x, y)
    for cells in [None, 1, [1], [(0,)], [(0, 0, 0)], [(0, 2)], [(False, 1)], [(1, 1.)], [(-1, 0)]]:
        with pytest.raises(ValueError, match='cell'):
            session.update_cells(image, x, y, cells)
    for frame, edges in [(image, [0, 16.01, 32]), (image, [0, 32]), (image[:-1], x)]:
        with pytest.raises(ValueError, match='recognize_full'):
            session.update_cells(frame, edges, y, [])
    for cfg, key, value in [(loaded.metadata, 'extraction_implementation', REFERENCE_EXTRACTOR),
                            (loaded.metadata['preprocessing'], 'extraction_method', 'fractional')]:
        original = cfg[key]
        cfg[key] = value
        with pytest.raises(ValueError, match='recognize_full'):
            session.update_cells(image, x, y, [(0, 0)])
        cfg[key] = original
    with pytest.raises(ValueError, match='no extraction-valid'):
        session.recognize_full(image, [-20, -10], y)
    compare(session.update_cells(image, x, y, []), init)
    with torch.no_grad():
        loaded.model.content_head.bias[0].add_(1)
    with pytest.raises(ValueError, match='recognize_full'):
        session.update_cells(image, x, y, [])
    new = session.recognize_full(image, x, y)
    assert not np.array_equal(new.content_logits, init.content_logits)
    session.reset()
    with pytest.raises(ValueError, match='recognize_full'):
        session.update_cells(image, x, y, [(0, 1)])


@pytest.mark.parametrize('architecture', ALL_ARCHITECTURES)
@pytest.mark.parametrize('extractor', [REFERENCE_EXTRACTOR, TORCH_EXTRACTOR])
def test_snapshot_ownership_and_no_work_on_empty(architecture, extractor, monkeypatch):
    from contextlib import contextmanager
    loaded = loaded_model(architecture, extractor)
    session = IncrementalBoardSession(loaded)
    image = np.random.default_rng(21).integers(0, 256, (32, 32, 3), dtype=np.uint8)
    edges = [0, 16, 32]
    first = session.recognize_full(image, edges, edges)
    image[8, 8] ^= 255
    second = session.update_cells(image, edges, edges, [(0, 0)])
    expected = recognize_board(loaded, image, edges, edges)
    compare(second, expected)
    for result in (first, second):
        for value in vars(result).values():
            if isinstance(value, np.ndarray):
                value.fill(0)
    spans = []

    @contextmanager
    def trace(name, **metadata):
        spans.append(name)
        yield

    def unexpected(*args, **kwargs):
        pytest.fail('redundant work on a cache hit')

    with monkeypatch.context() as patch:
        for name in ('_decode_predictions', '_prediction_arrays', '_normalize_cells'):
            patch.setattr(inference, name, unexpected)
        patch.setattr(loaded.model.encoder, 'forward', unexpected)
        same = session.update_cells(image.copy(), edges, edges, [(0, 0)], trace=trace)
        assert 'Compare selected inputs' in spans and 'Extraction' in spans
        spans.clear()
        for name in ('extract_cells', 'extract_cells_torch', '_compare_selected', '_synchronize'):
            patch.setattr(inference, name, unexpected)
        patch.setattr(torch, 'from_numpy', unexpected)
        empty = session.update_cells(255-image, edges, edges, [], trace=trace)
    assert spans == ['Output materialization', 'Copy cached CPU predictions']
    work = empty.incremental_workload
    assert work.reused_cpu_predictions and work.reused_slots == work.total_slots
    assert work.compared_slots == work.extracted_slots == work.encoder_calls == work.physical_encoder_inputs == 0
    assert work.bucket_size is work.batch_utilization is None
    assert empty.timing.extraction == empty.timing.change_detection == empty.timing.input_preparation == 0
    assert empty.timing.forward == empty.timing.decoding == 0
    compare(same, expected)
    for name, value in vars(same).items():
        if isinstance(value, np.ndarray):
            assert not np.shares_memory(value, getattr(empty, name))
            value.fill(0)
    compare(empty, expected)
    compare(session.update_cells(image, edges, edges, []), expected)


@pytest.mark.parametrize('failure', ['extract_cells_torch', 'encoder', 'classify_surface', '_decode_predictions',
                                     '_prediction_arrays', 'BoardRecognitionResult'])
def test_failed_updates_are_transactional(monkeypatch, failure):
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    edges = [0, 16, 32]
    original = session.recognize_full(image, edges, edges)
    cache = session._cache
    image[8, 8] = 255

    def fail(*args, **kwargs):
        raise RuntimeError('injected failure')

    with monkeypatch.context() as patch:
        if failure == 'encoder':
            patch.setattr(loaded.model.encoder, 'forward', fail)
        elif failure == 'classify_surface':
            patch.setattr(loaded.model, failure, fail)
        else:
            patch.setattr(inference, failure, fail)
        with pytest.raises(RuntimeError, match='injected failure'):
            session.update_cells(image, edges, edges, [(0, 0)], batch_policy=EncoderBatchPolicy())
    assert session._cache is cache
    compare(session.update_cells(image, edges, edges, []), original)
    recovered = session.update_cells(image, edges, edges, [(0, 0)])
    assert recovered.incremental_workload.changed_indices == (0,)
    compare(recovered, recognize_board(loaded, image, edges, edges))


def test_custom_buckets_and_normalization_only_for_changed_cells(monkeypatch):
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 48, 3), np.uint8)
    edges = ([0, 16, 32, 48], [0, 16, 32])
    session.recognize_full(image, *edges)
    normalized, batches = [], []
    normalize = inference._normalize_cells

    def record(cells, device):
        normalized.append(normalize(cells, device))
        return normalized[-1]

    monkeypatch.setattr(inference, '_normalize_cells', record)
    hook = loaded.model.encoder.register_forward_pre_hook(lambda _, args: batches.append(args[0]))
    selection = list(np.ndindex(2, 3))
    for n, buckets, bucket in [(1, (2, 4), 2), (2, (2, 4), 2), (3, (2, 4), 4),
                               (5, (2, 4), None), (6, (8,), 8)]:
        for r, c in selection[:n]:
            image[16*r+8, 16*c+8] ^= 255
        actual = session.update_cells(image, *edges, reversed(selection), batch_policy=EncoderBatchPolicy(buckets=buckets))
        work = actual.incremental_workload
        assert work.bucket_size == bucket and work.encoded_slots == n
        assert len(normalized[-1]) == n and len(batches[-1]) == (bucket or n)
        assert (batches[-1] is normalized[-1]) == (work.padded_encoder_inputs == 0)
        embeddings = session._cache.embeddings
        assert embeddings.untyped_storage().nbytes() == embeddings.numel() * embeddings.element_size()
    hook.remove()


def test_validity_change_alone_updates_context(monkeypatch):
    loaded = loaded_model(ADAPTIVE_SURFACE_FILM_ARCHITECTURE, TORCH_EXTRACTOR)
    session = IncrementalBoardSession(loaded)
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    edges = [0, 16, 32]
    initial = session.recognize_full(image, edges, edges)
    extract = inference.extract_cells_torch

    def invalidate(*args, **kwargs):
        result = extract(*args, **kwargs)
        result.valid[0] = False
        return result

    with monkeypatch.context() as patch:
        patch.setattr(inference, 'extract_cells_torch', invalidate)
        updated = session.update_cells(image, edges, edges, [(1, 0), (1, 1)])
    assert updated.incremental_workload.changed_indices == (2,)
    assert updated.incremental_workload.context_slots == 4
    assert updated.extraction_valid.tolist() == [[True, True], [False, True]]
    assert initial.extraction_valid.all()
    restored = session.update_cells(image, edges, edges, [(1, 0)])
    assert restored.incremental_workload.changed_indices == (2,)
    compare(restored, initial)
