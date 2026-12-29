"""Schema 3 exporter orchestration and worker determinism."""
from copy import deepcopy
from dataclasses import replace
import json

from PIL import Image
import pytest

pytest.importorskip('synthetic_scenes')

from cell_recognition.dataset import BoardDataset, validate_dataset
from cell_recognition.dataset import generator
from cell_recognition.dataset.generation_config import GenerationConfig
from conftest import disabled_legibility_policy
from cell_recognition.dataset.schema import INCOMPLETE_MARKER
from synthetic_scenes.source_rejection import SourceRejected


def _local_config(**overrides):
    config = GenerationConfig(train=2, val=1, test=0, progress=False, gameplay_mode_weights={'normal': 1})
    policy = config.sampling
    board = replace(policy.board, board_size_weights={'beginner': 1})
    gameplay = replace(policy.gameplay, progress_category_weights={'finished': 1},
                       finished_status_weights={'won': 1})
    style = replace(policy.appearance.style, appearance_mode_weights={'default': 1},
                    board_style_weights={'classic': 1})
    appearance = replace(policy.appearance, style=style)
    return replace(config, sampling=replace(policy, board=board, gameplay=gameplay, appearance=appearance), **overrides)


def test_spawned_and_sequential_export_match(tmp_path):
    config = _local_config()
    roots = (tmp_path / 'one', tmp_path / 'two')
    first = generator.generate_dataset(roots[0], config)
    second = generator.generate_dataset(roots[1], replace(config, workers=2))
    assert first['config_sha256'] == second['config_sha256']
    for split in ('train', 'val', 'test'):
        for index in range(getattr(config, split)):
            for name in ('image.png', 'annotation.json'):
                path = f'{split}/{index:06d}/{name}'
                assert (roots[0] / path).read_bytes() == (roots[1] / path).read_bytes()
    for root in roots:
        report = validate_dataset(root, level='extraction')
        assert report['valid'] and report['generation_report']['status'] == 'matched'
        assert not (root / INCOMPLETE_MARKER).exists()


def test_bounded_retry_failure_and_incomplete_marker(tmp_path, monkeypatch):
    def reject(**kwargs):
        raise SourceRejected('too large', reason='source_fit')
    monkeypatch.setattr(generator, 'generate_source', reject)
    root = tmp_path / 'failed'
    config = _local_config(train=1, val=0, max_attempts=2)
    with pytest.raises(generator.GenerationExhaustedError):
        generator.generate_dataset(root, config)
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert (root / INCOMPLETE_MARKER).exists()
    assert not (root / 'dataset.json').exists()
    assert report['splits']['train']['attempts'] == 2
    assert report['splits']['train']['rejection_reasons'] == {'source_fit': 2}
    assert report['failure']['sample_id'] == '000000'


def test_unexpected_error_is_not_rejected(tmp_path, monkeypatch):
    def fail(**kwargs):
        raise RuntimeError('unexpected implementation error')
    monkeypatch.setattr(generator, 'generate_source', fail)
    root = tmp_path / 'failed'
    with pytest.raises(RuntimeError, match='unexpected implementation error'):
        generator.generate_dataset(root, _local_config(train=1, val=0))
    report = json.loads((root / generator.REPORT_NAME).read_text())
    assert report['splits']['train']['attempts'] == 1
    assert report['splits']['train']['rejections'] == 0
    assert (root / INCOMPLETE_MARKER).exists()


def test_retry_export_report_and_corruption(tmp_path, monkeypatch, record_v5):
    _, original = record_v5
    calls = []
    def sample(**kwargs):
        calls.append(kwargs['attempt'])
        if kwargs['attempt'] == 0:
            raise SourceRejected('retry', reason='source_fit')
        return Image.new('RGB', (187, 187)), {}, {}
    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result['config_sha256'] = config_sha256
        result['provenance']['attempt'] = attempt
        result['provenance']['attempt_seed'] = f'42:{split}:0:{attempt}:scene'
        return result
    monkeypatch.setattr(generator, 'generate_source', sample)
    monkeypatch.setattr(generator, 'build_annotation', annotation)
    root = tmp_path / 'ok'
    config = GenerationConfig(sampling=disabled_legibility_policy(), train=1, val=0, test=0, progress=False)
    summary = generator.generate_dataset(root, config)
    assert calls == [0, 1]
    assert summary['schema_version'] == 5
    assert summary['splits']['train']['rejection_reasons'] == {'source_fit': 1}
    result = validate_dataset(root, level='extraction')
    assert result['valid'] and result['generation_report']['status'] == 'matched'
    assert result['statistics']['cells'] == 81
    assert result['statistics']['supervision']['visible']['counts']['five'] == 1
    path = root / generator.REPORT_NAME
    saved = json.loads(path.read_text())
    saved['splits']['train']['attempts'] += 1
    path.write_text(json.dumps(saved))
    result = validate_dataset(root)
    assert not result['valid'] and result['generation_report']['status'] == 'mismatch'
    saved['splits']['train']['attempts'] -= 1
    saved['statistics']['supervision']['visible']['counts']['five'] = 0
    path.write_text(json.dumps(saved))
    result = validate_dataset(root)
    assert not result['valid'] and result['generation_report']['status'] == 'mismatch'
    path.unlink()
    assert not validate_dataset(root)['valid']


def test_test_only_export_and_empty_split_validation(tmp_path, monkeypatch, record_v5):
    _, original = record_v5

    def sample(**kwargs):
        return Image.new("RGB", (187, 187)), {}, {}

    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result.update(split=split, sample_id=sample_id, config_sha256=config_sha256)
        result["provenance"]["attempt"] = attempt
        result["provenance"]["attempt_seed"] = f"42:{split}:0:{attempt}:scene"
        return result

    monkeypatch.setattr(generator, "generate_source", sample)
    monkeypatch.setattr(generator, "build_annotation", annotation)
    root = tmp_path / "test-only"
    config = GenerationConfig(sampling=disabled_legibility_policy(), train=0, val=0, test=1, progress=False)
    summary = generator.generate_dataset(root, config)
    for split in ("train", "val"):
        assert (root / split).is_dir()
        assert len(BoardDataset(root, split)) == 0
        assert summary["splits"][split]["requested_boards"] == 0
        assert summary["splits"][split]["exported_boards"] == 0
    report = validate_dataset(root, level="images")
    assert report["valid"] and report["generation_report"]["status"] == "matched"
    assert report["splits"]["test"]["annotations_validated"] == 1
    assert report["splits"]["val"]["statistics"]["supervision"]["visible"]["proportions"]["hidden"] is None
    assert not any(item["split"] in ("train", "val") for item in report["warnings"])
    (root / "train").rmdir()
    assert not validate_dataset(root)["valid"]
    (root / "train").mkdir()
    (root / "test" / "000000" / "image.png").unlink()
    assert not validate_dataset(root)["valid"]


def test_destination_safety_and_config_interface(tmp_path):
    root = tmp_path / 'occupied'
    root.mkdir()
    (root / 'keep').write_text('keep')
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root, _local_config())
    with pytest.raises(TypeError):
        generator.generate_dataset(tmp_path / 'invalid', 'smoke')
    assert (root / 'keep').read_text() == 'keep'


def test_cross_split_identity_is_retried(tmp_path, monkeypatch, record_v5):
    _, original = record_v5
    def sample(**kwargs):
        return Image.new('RGB', (187, 187)), {}, kwargs
    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result.update(split=split, sample_id=sample_id, config_sha256=config_sha256)
        result['provenance']['attempt'] = attempt
        result['provenance']['attempt_seed'] = f'42:{split}:0:{attempt}:scene'
        if split == 'val' and attempt:
            result['source']['board_id'] = 'board-' + 'c' * 64
            result['source']['game_state_id'] = 'state-' + 'd' * 64
        return result
    monkeypatch.setattr(generator, 'generate_source', sample)
    monkeypatch.setattr(generator, 'build_annotation', annotation)
    config = GenerationConfig(sampling=disabled_legibility_policy(), train=1, val=1, test=0, progress=False)
    root = tmp_path / 'identity'
    summary = generator.generate_dataset(root, config)
    assert summary['splits']['val']['rejection_reasons'] == {'cross_split_board': 1}
    report = validate_dataset(root, level='metadata')
    assert report['valid'] and not report['identities']['board']['cross_split_overlaps']


def test_failure_report_error_preserves_original_and_initial_marker(tmp_path, monkeypatch):
    original = RuntimeError('source failed')
    def fail_source(**kwargs):
        raise original
    def fail_report(path, value):
        if path.name == generator.REPORT_NAME:
            raise RuntimeError('report failed')
        raise AssertionError('unexpected write')
    monkeypatch.setattr(generator, 'generate_source', fail_source)
    monkeypatch.setattr(generator, '_write_json', fail_report)
    config = _local_config(train=1, val=0)
    root = tmp_path / 'failed-report'
    with pytest.raises(RuntimeError) as error:
        generator.generate_dataset(root, config)
    assert error.value is original
    assert any('report failed' in note for note in original.__notes__)
    marker = json.loads((root / INCOMPLETE_MARKER).read_text())
    assert marker['generation_config'] == json.loads(json.dumps(config.to_dict()))
    assert marker['config_sha256'] == generator.config_fingerprint(config)
    assert 'collected_manifest_records' not in marker


def test_observation_publication_is_atomic_and_uses_shared_png(tmp_path, monkeypatch):
    directory = tmp_path / '000000'
    original = generator.export_png
    calls = []
    def export(image, path, **kwargs):
        calls.append((path, kwargs))
        assert not directory.exists()
        return original(image, path, **kwargs)
    monkeypatch.setattr(generator, 'export_png', export)
    generator._write_observation(directory, Image.new('RGB', (2, 2)), {'value': 1}, 3)
    assert calls[0][1] == {'encoder': 'pillow', 'compression': 3}
    assert (directory / 'image.png').is_file() and (directory / 'annotation.json').is_file()
    assert not (tmp_path / '.000000.pending').exists()
    with Image.open(directory / 'image.png') as image:
        assert image.mode == 'RGB'


def test_failed_observation_write_does_not_publish_directory(tmp_path, monkeypatch):
    directory = tmp_path / '000000'
    def fail(*args, **kwargs):
        raise OSError('encoding failed')
    monkeypatch.setattr(generator, 'export_png', fail)
    with pytest.raises(OSError, match='encoding failed'):
        generator._write_observation(directory, Image.new('RGB', (1, 1)), {}, 1)
    assert not directory.exists()
    assert (tmp_path / '.000000.pending').is_dir()


def test_same_split_repeated_identity_is_permitted(tmp_path, monkeypatch, record_v5):
    _, original = record_v5
    def sample(**kwargs):
        return Image.new('RGB', (187, 187)), {}, kwargs
    def annotation(image, annotations, provenance, *, split, sample_id, config_sha256, attempt):
        result = deepcopy(original)
        result.update(split=split, sample_id=sample_id, config_sha256=config_sha256)
        result['provenance']['attempt'] = attempt
        result['provenance']['attempt_seed'] = f"42:{split}:{int(sample_id)}:{attempt}:scene"
        return result
    monkeypatch.setattr(generator, 'generate_source', sample)
    monkeypatch.setattr(generator, 'build_annotation', annotation)
    summary = generator.generate_dataset(tmp_path / 'repeat', GenerationConfig(sampling=disabled_legibility_policy(), train=2, val=0, test=0, progress=False))
    assert summary['splits']['train']['exported_boards'] == 2
    assert summary['splits']['train']['rejections'] == 0


def test_preparation_precedes_pool_and_is_once_per_export(tmp_path, monkeypatch):
    from synthetic_scenes.assets.fonts import google

    events = []
    pool = generator.worker_pool
    monkeypatch.setattr(google, 'download', lambda: events.append('prepare'))

    def start(*args, **kwargs):
        events.append('pool')
        return pool(*args, **kwargs)

    monkeypatch.setattr(generator, 'worker_pool', start)
    root = tmp_path / 'dataset'
    generator.generate_dataset(root, _local_config(workers=1))
    with pytest.raises(FileExistsError):
        generator.generate_dataset(root, _local_config())
    assert events == ['prepare', 'pool']


def test_preparation_failure_blocks_pool(tmp_path, monkeypatch):
    from synthetic_scenes.assets.fonts import google

    def offline():
        raise OSError('offline')

    monkeypatch.setattr(google, 'download', offline)
    monkeypatch.setattr(generator, 'worker_pool', lambda *args, **kwargs: pytest.fail('worker started'))
    root = tmp_path / 'failed'
    with pytest.raises(OSError, match='offline'):
        generator.generate_dataset(root, _local_config())
    assert (root / INCOMPLETE_MARKER).exists()
    assert not (root / 'dataset.json').exists()
