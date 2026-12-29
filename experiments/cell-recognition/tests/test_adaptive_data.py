"""Adaptive extraction uses saved pitch, without changing source pixels or labels."""
import json

import numpy as np
from PIL import Image
import pytest
import torch

from cell_recognition.data import (
    NativeBoardDataset, TorchBoardDataset, collate_boards, collate_native_boards,
    prepare_native_batch, rgb_cells_to_tensor,
)
from cell_recognition.data import native
from cell_recognition.dataset import BoardDataset, loader
from synthetic_scenes.pitch_capture import lattice_edges, padded_size
from cell_recognition.dataset.schema import validate_annotation
from cell_recognition.models import AdaptiveSurfaceFiLMNet


def _rewrite_resolution(root, sample_id, *, body, requested):
    """Create a valid saved observation with a different native/capture pitch."""
    directory = root / 'train' / sample_id
    annotation_path = directory / 'annotation.json'
    annotation = json.loads(annotation_path.read_text())
    manifest = json.loads((root / 'dataset.json').read_text())
    source, provenance = annotation['source'], annotation['provenance']
    rendering = source['rendering']
    params = rendering['style_parameters']
    gap = params['gap']
    pitch = body + gap
    for key in ('cell_size', 'base_cell_size', 'cell_width', 'cell_height'):
        params[key] = body
    for key in ('pitch', 'pitch_x', 'pitch_y'):
        params[key] = pitch
    counts = source['columns'], source['rows']
    native_size = tuple(n * pitch - gap for n in counts)
    rendering['native_size'] = list(native_size)
    padded = padded_size(native_size, gap)
    factor = requested / pitch
    size = tuple(round(n * factor) for n in padded)
    scales = [actual / original for actual, original in zip(size, padded)]
    source['image_size'] = list(size)
    for key, count, scale, extent in zip(('x_edges', 'y_edges'), counts, scales, size):
        source[key] = [min(v, extent) for v in lattice_edges(count, pitch, gap, scale)]
    for key in ('requested_scene', 'fitted_scene', 'resolved_scene'):
        provenance[key]['windows'][0]['content']['appearance']['cell_size'] = body
    provenance['resolved_scene']['layout'][0].update(cell_size=body, content_size=list(native_size))
    provenance['sampling']['games'][0]['board'].update(cell_size=body)
    provenance['sampling']['capture']['resize_factor'] = factor
    provenance['capture_transform'].update(resize_factor=factor, actual_scale=scales)
    for key in ('fitted_scene', 'resolved_scene'):
        provenance[key]['windows'][0]['content']['appearance']['legibility_capture_scale'] = scales
        provenance[key]['windows'][0]['content']['appearance']['legibility_pitch_scale'] = scales
    font = params['symbol_legibility']['font']
    font['minimum_stage_dimensions'] = [value * min(1., scale)
                                        for value, scale in zip(font['native_dimensions'], scales, strict=True)]
    font['minimum_met'] = font['minimum_stage_dimensions'][1] >= font['minimum_glyph_height']
    font['final_dimensions'] = [value * scale for value, scale in zip(font['native_dimensions'], scales, strict=True)]
    provenance['pitch_sampling'].update(requested_pitch=requested)
    provenance['final_pitch'] = [pitch * scale for scale in scales]
    validate_annotation(annotation, manifest=manifest)
    annotation_path.write_text(json.dumps(annotation))
    rgb = np.random.default_rng(12).integers(0, 256, (*reversed(size), 3), dtype=np.uint8)
    Image.fromarray(rgb).save(directory / 'image.png')
    return annotation


@pytest.mark.parametrize('adapter', [TorchBoardDataset, NativeBoardDataset])
def test_resolution_planning_is_metadata_only(completed_dataset, monkeypatch, adapter):
    root = completed_dataset[0]
    source = BoardDataset(root, 'train')
    original = source.load_metadata
    reads = []

    def load(index):
        reads.append(index)
        return original(index)

    def unexpected(*args, **kwargs):
        pytest.fail('Resolution planning must not decode or extract images')

    monkeypatch.setattr(source, 'load_metadata', load)
    monkeypatch.setattr(loader, '_read_rgb_png', unexpected)
    monkeypatch.setattr(loader, 'extract_cells', unexpected)
    monkeypatch.setattr(native, 'extract_cells_torch', unexpected)
    adaptive = adapter(source, extraction_mode='adaptive')
    assert reads == []
    assert adaptive.resolution_at(0) == (21, 21)
    assert adaptive.resolution_at(-1) == (21, 21)
    metadata = original(0)
    assert adaptive.resolution_for_metadata(metadata) == (21, 21)
    assert reads == [0, -1]
    fixed = adapter(source)
    assert fixed.resolution_for_metadata(metadata) == (32, 32)
    assert adapter(source, output_height=5, output_width=7).resolution_for_metadata(metadata) == (5, 7)
    with pytest.raises(IndexError):
        adaptive.resolution_at(2)


@pytest.mark.parametrize('adapter', [TorchBoardDataset, NativeBoardDataset])
@pytest.mark.parametrize('options, message', [
    ({'extraction_mode': 'invalid'}, 'extraction_mode'),
    ({'extraction_method': 'invalid'}, 'extraction_method'),
    ({'extraction_mode': 'adaptive', 'output_height': 32}, 'fixed output dimensions'),
    ({'extraction_mode': 'adaptive', 'output_width': 12}, 'fixed output dimensions'),
    ({'output_height': 0}, 'positive integer'),
    ({'output_width': True}, 'positive integer'),
    ({'output_width': 8.5}, 'positive integer'),
])
def test_invalid_extraction_options(adapter, options, message, completed_dataset):
    with pytest.raises(ValueError, match=message):
        adapter(BoardDataset(completed_dataset[0], 'train'), **options)


@pytest.mark.parametrize('body,requested,expected', [
    (18, 8.2, 8),
    (18, 13.68, 14),
    (18, 20., 20),
    (46, 48., 32),
])
def test_adaptive_cpu_and_device_extraction_match_reference(completed_dataset, body, requested, expected):
    root = completed_dataset[0]
    annotation = _rewrite_resolution(root, '000001', body=body, requested=requested)
    source = BoardDataset(root, 'train')
    board = source[1]
    raw_before = board.image.copy()
    cpu = TorchBoardDataset(source, extraction_mode='adaptive')
    device = NativeBoardDataset(source, extraction_mode='adaptive')
    assert cpu.resolution_at(1) == device.resolution_at(1) == (expected, expected)
    cpu_sample = cpu[1]
    native_sample = device[1]
    reference = board.extract(output_height=expected, output_width=expected,
                              extraction_method="hybrid").flatten()
    expected_tensor = rgb_cells_to_tensor(reference.images)
    assert cpu_sample.images.shape == (30, 3, expected, expected)
    assert (native_sample.output_height, native_sample.output_width) == (expected, expected)
    np.testing.assert_array_equal(native_sample.board.image, raw_before)
    cpu_batch = collate_boards([cpu_sample])
    native_batch = prepare_native_batch(collate_native_boards([native_sample]), 'cpu')
    torch.testing.assert_close(cpu_batch.images, expected_tensor, rtol=0, atol=0)
    torch.testing.assert_close(native_batch.images, expected_tensor, rtol=0, atol=1/255 + 1e-7)
    for field in ('visible', 'surface', 'content', 'surface_valid', 'extraction_valid',
                  'row_indices', 'column_indices', 'board_offsets', 'board_shapes', 'board_indices'):
        torch.testing.assert_close(getattr(cpu_batch, field), getattr(native_batch, field))
    for metadata in (cpu_sample.metadata, native_sample.metadata):
        assert metadata.annotation == annotation
        np.testing.assert_array_equal(metadata.x_edges, board.metadata.x_edges)
        np.testing.assert_array_equal(metadata.y_edges, board.metadata.y_edges)
    assert cpu_batch.extraction_valid.all()
    assert TorchBoardDataset(source)[1].images.shape == (30, 3, 32, 32)


def test_same_resolution_boards_collate_and_feed_adaptive_model(completed_dataset):
    source = BoardDataset(completed_dataset[0], 'train')
    cpu = TorchBoardDataset(source, extraction_mode='adaptive')
    device = NativeBoardDataset(source, extraction_mode='adaptive')
    first = collate_boards([cpu[1], cpu[0]])
    second = prepare_native_batch(collate_native_boards([device[1], device[0]]), 'cpu')
    assert first.images.shape == second.images.shape == (111, 3, 21, 21)
    assert first.board_offsets.tolist() == second.board_offsets.tolist() == [0, 30, 111]
    assert [m.sample_id for m in second.metadata] == ['000001', '000000']
    torch.testing.assert_close(first.images, second.images, rtol=0, atol=1/255 + 1e-7)
    model = AdaptiveSurfaceFiLMNet().eval()
    with torch.inference_mode():
        output = model(second.images, second.board_offsets, second.extraction_valid)
    assert output.surface_logits.shape == (111, 2)
    assert output.content_logits.shape == (111, 15)


@pytest.mark.parametrize('adapter,collate', [
    (TorchBoardDataset, collate_boards), (NativeBoardDataset, collate_native_boards),
])
def test_mixed_resolutions_remain_separate(completed_dataset, adapter, collate):
    root = completed_dataset[0]
    _rewrite_resolution(root, '000001', body=18, requested=13.68)
    dataset = adapter(BoardDataset(root, 'train'), extraction_mode='adaptive')
    assert [dataset.resolution_at(i) for i in range(len(dataset))] == [(21, 21), (14, 14)]
    with pytest.raises(ValueError, match='same extraction resolution'):
        collate([dataset[0], dataset[1]])


def test_native_adaptive_loading_defers_extraction(completed_dataset, monkeypatch):
    calls = []
    original = native.extract_cells_torch

    def record(*args, **kwargs):
        calls.append((kwargs['output_height'], kwargs['output_width']))
        return original(*args, **kwargs)

    monkeypatch.setattr(native, 'extract_cells_torch', record)
    dataset = NativeBoardDataset(BoardDataset(completed_dataset[0], 'train'), extraction_mode='adaptive')
    batch = collate_native_boards([dataset[0], dataset[1]])
    assert calls == []
    prepare_native_batch(batch, 'cpu')
    assert calls == [(21, 21), (21, 21)]


def test_adaptive_method_override_preserves_fractional_comparison(completed_dataset):
    root = completed_dataset[0]
    _rewrite_resolution(root, '000001', body=18, requested=13.68)
    source = BoardDataset(root, 'train')
    board = source[1]
    reference = rgb_cells_to_tensor(board.extract(output_height=14, output_width=14).flatten().images)
    cpu = TorchBoardDataset(source, extraction_mode='adaptive', extraction_method='fractional')
    device = NativeBoardDataset(source, extraction_mode='adaptive', extraction_method='fractional')
    assert device[1].extraction_method == 'fractional'
    torch.testing.assert_close(cpu[1].images, reference, rtol=0, atol=0)
    packed = prepare_native_batch(collate_native_boards([device[1]]), 'cpu')
    torch.testing.assert_close(packed.images, reference, rtol=0, atol=1/255+1e-7)
    hybrid = TorchBoardDataset(source, extraction_mode='adaptive')
    assert hybrid.extraction_method == 'hybrid'
    assert not torch.equal(hybrid[1].images, reference)
    assert NativeBoardDataset(source)[1].extraction_method == 'fractional'


@pytest.mark.parametrize('adapter', [TorchBoardDataset, NativeBoardDataset])
@pytest.mark.parametrize('mixed', [False, True])
def test_adaptive_loader_buckets_validated_boards(completed_dataset, monkeypatch, adapter, mixed):
    from cell_recognition.data import make_board_loader

    root = completed_dataset[0]
    if mixed:
        _rewrite_resolution(root, '000001', body=18, requested=13.68)
    source = BoardDataset(root, 'train')
    dataset = adapter(source, extraction_mode='adaptive')
    original = source.load_metadata
    reads = []

    def record(index):
        reads.append(index)
        return original(index)

    def unexpected(*args, **kwargs):
        pytest.fail('Batch planning must not decode images')

    with monkeypatch.context() as m:
        m.setattr(source, 'load_metadata', record)
        m.setattr(loader, '_read_rgb_png', unexpected)
        batches = make_board_loader(dataset, cell_budget=111, shuffle=False)
        assert len(batches) == (2 if mixed else 1)
        assert reads == [0, 1]
    model = AdaptiveSurfaceFiLMNet().eval()
    seen = []
    shapes = []
    offsets = []
    for batch in batches:
        if adapter is NativeBoardDataset:
            batch = prepare_native_batch(batch, 'cpu')
        seen.extend(m.sample_id for m in batch.metadata)
        shapes.append(tuple(batch.images.shape))
        offsets.append(batch.board_offsets.tolist())
        with torch.inference_mode():
            output = model(batch.images, batch.board_offsets, batch.extraction_valid)
        assert output.surface_logits.shape == (batch.num_cells, 2)
        assert output.content_logits.shape == (batch.num_cells, 15)
    assert seen == ['000000', '000001']
    assert shapes == ([(81, 3, 21, 21), (30, 3, 14, 14)] if mixed else [(111, 3, 21, 21)])
    assert offsets == ([[0, 81], [0, 30]] if mixed else [[0, 81, 111]])
